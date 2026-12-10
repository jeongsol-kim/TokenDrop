from typing import Optional, Union, List, Dict, Any, Callable, Tuple

import torch
import torch.nn.functional as F
import numpy as np
import types
import cv2
import time

from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit import QwenImageEditPipeline, calculate_dimensions, calculate_shift, retrieve_timesteps
from diffusers.image_processor import PipelineImageInput

from diffusers.utils import is_torch_xla_available, logging 
from diffusers.utils import USE_PEFT_BACKEND, logging, scale_lora_layers, unscale_lora_layers
from diffusers.pipelines.qwenimage.pipeline_output import QwenImagePipelineOutput
from diffusers.models.transformers.transformer_2d import Transformer2DModelOutput

if is_torch_xla_available():
    import torch_xla.core.xla_model as xm

    XLA_AVAILABLE = True
else:
    XLA_AVAILABLE = False


logger = logging.get_logger(__name__)  # pylint: disable=invalid-name

def gaussian_blur(img, kernel_size=5, sigma=2.0):
    orig_type = img.dtype
    img = img.to(torch.float32)
    ch = img.shape[1]
    x = torch.arange(kernel_size, dtype=torch.float32) - kernel_size // 2
    kernel_1d = torch.exp(-0.5 * (x/sigma)**2)
    kernel_1d = kernel_1d / kernel_1d.sum()
    kernel_2d = kernel_1d[:, None] * kernel_1d[None, :]
    kernel_2d = kernel_2d.to(img.device)
    kernel_2d = kernel_2d.expand(ch, 1, kernel_size, kernel_size)
    return F.conv2d(img, kernel_2d, padding=kernel_size//2, groups=ch).to(orig_type)


def morph_erode(mask, k=3):
    pad = k // 2
    return -F.max_pool2d(-mask, kernel_size=k, stride=1, padding=pad)

def morph_dilate(mask, k=3):
    pad = k // 2
    return F.max_pool2d(mask, kernel_size=k, stride=1, padding=pad)

def morph_close(mask, k=3):
    return morph_dilate(morph_erode(mask, k), k)

def morph_open(mask, k=3):
    return morph_erode(morph_dilate(mask, k), k)

def changed_forward_transformer(
    self,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor = None,
    encoder_hidden_states_mask: torch.Tensor = None,
    timestep: torch.LongTensor = None,
    img_shapes: Optional[List[Tuple[int, int, int]]] = None,
    txt_seq_lens: Optional[List[int]] = None,
    guidance: torch.Tensor = None,  # TODO: this should probably be removed
    attention_kwargs: Optional[Dict[str, Any]] = None,
    controlnet_block_samples=None,
    return_dict: bool = True,
    keep_idx: Optional[torch.Tensor] = None,
) -> Union[torch.Tensor, Transformer2DModelOutput]:

    if attention_kwargs is not None:
        attention_kwargs = attention_kwargs.copy()
        lora_scale = attention_kwargs.pop("scale", 1.0)
    else:
        lora_scale = 1.0

    if USE_PEFT_BACKEND:
        # weight the lora layers by setting `lora_scale` for each PEFT layer
        scale_lora_layers(self, lora_scale)
    else:
        if attention_kwargs is not None and attention_kwargs.get("scale", None) is not None:
            logger.warning(
                "Passing `scale` via `joint_attention_kwargs` when not using the PEFT backend is ineffective."
            )

    hidden_states = self.img_in(hidden_states)

    timestep = timestep.to(hidden_states.dtype)
    encoder_hidden_states = self.txt_norm(encoder_hidden_states)
    encoder_hidden_states = self.txt_in(encoder_hidden_states)

    if guidance is not None:
        guidance = guidance.to(hidden_states.dtype) * 1000

    temb = (
        self.time_text_embed(timestep, hidden_states)
        if guidance is None
        else self.time_text_embed(timestep, guidance, hidden_states)
    )

    image_rotary_emb = self.pos_embed(img_shapes, txt_seq_lens, device=hidden_states.device)

    num_noise_tokens = img_shapes[0][0][0] * img_shapes[0][0][1] * img_shapes[0][0][2]
    noise_rotary_emb = image_rotary_emb[0][:num_noise_tokens]
    source_rotary_emb = image_rotary_emb[0][num_noise_tokens:]

    # drop emb
    if keep_idx is not None:
        source_rotary_emb = source_rotary_emb[keep_idx]
        image_rotary_emb = (torch.cat([noise_rotary_emb, source_rotary_emb], dim=0), image_rotary_emb[1])

    for index_block, block in enumerate(self.transformer_blocks):
        if torch.is_grad_enabled() and self.gradient_checkpointing:
            encoder_hidden_states, hidden_states = self._gradient_checkpointing_func(
                block,
                hidden_states,
                encoder_hidden_states,
                encoder_hidden_states_mask,
                temb,
                image_rotary_emb,
            )

        else:
            encoder_hidden_states, hidden_states = block(
                hidden_states=hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                encoder_hidden_states_mask=encoder_hidden_states_mask,
                temb=temb,
                image_rotary_emb=image_rotary_emb,
                joint_attention_kwargs=attention_kwargs,
            )

        # controlnet residual
        if controlnet_block_samples is not None:
            interval_control = len(self.transformer_blocks) / len(controlnet_block_samples)
            interval_control = int(np.ceil(interval_control))
            hidden_states = hidden_states + controlnet_block_samples[index_block // interval_control]

    # Use only the image part (hidden_states) from the dual-stream blocks
    hidden_states = self.norm_out(hidden_states, temb)
    output = self.proj_out(hidden_states)

    if USE_PEFT_BACKEND:
        # remove `lora_scale` from each PEFT layer
        unscale_lora_layers(self, lora_scale)

    if not return_dict:
        return (output,)

    return Transformer2DModelOutput(sample=output)

class QwenImageEditTokenDropPipeline(QwenImageEditPipeline):

    def token_drop(self, image_latents, drop_ratio):
        num_tokens = image_latents.shape[1]
        num_to_keep = int(num_tokens * (1-drop_ratio))
        # Generate a random permutation of indices from 0 to 4095
        random_indices = torch.randperm(num_tokens)[:num_to_keep]
        random_indices = torch.sort(random_indices).values.to(image_latents.device)

        image_latents = image_latents[:, random_indices, :]

        return image_latents, random_indices

    @torch.no_grad()
    def __call__(
        self,
        image: Optional[PipelineImageInput] = None,
        prompt: Union[str, List[str]] = None,
        negative_prompt: Union[str, List[str]] = None,
        true_cfg_scale: float = 4.0,
        height: Optional[int] = None,
        width: Optional[int] = None,
        num_inference_steps: int = 50,
        sigmas: Optional[List[float]] = None,
        guidance_scale: Optional[float] = None,
        num_images_per_prompt: int = 1,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        latents: Optional[torch.Tensor] = None,
        prompt_embeds: Optional[torch.Tensor] = None,
        prompt_embeds_mask: Optional[torch.Tensor] = None,
        negative_prompt_embeds: Optional[torch.Tensor] = None,
        negative_prompt_embeds_mask: Optional[torch.Tensor] = None,
        output_type: Optional[str] = "pil",
        return_dict: bool = True,
        attention_kwargs: Optional[Dict[str, Any]] = None,
        callback_on_step_end: Optional[Callable[[int, int, Dict], None]] = None,
        callback_on_step_end_tensor_inputs: List[str] = ["latents"],
        max_sequence_length: int = 512,
        # hyper-parameters for drop
        drop_ratio: float=0.0,
        drop_method: str = "random",
        drop_start: int = 0,
        omega: float = 0.0,
        kernel_size: int = 11,
        drop_ratios: Optional[List[float]] = None,
    ):
        ##### Change transformer forward to apply drop
        self.transformer.forward = types.MethodType(changed_forward_transformer, self.transformer)

        image_size = image[0].size if isinstance(image, list) else image.size
        calculated_width, calculated_height, _ = calculate_dimensions(1024 * 1024, image_size[0] / image_size[1])
        height = height or calculated_height
        width = width or calculated_width

        multiple_of = self.vae_scale_factor * 2
        width = width // multiple_of * multiple_of
        height = height // multiple_of * multiple_of

        # 1. Check inputs. Raise error if not correct
        self.check_inputs(
            prompt,
            height,
            width,
            negative_prompt=negative_prompt,
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds,
            prompt_embeds_mask=prompt_embeds_mask,
            negative_prompt_embeds_mask=negative_prompt_embeds_mask,
            callback_on_step_end_tensor_inputs=callback_on_step_end_tensor_inputs,
            max_sequence_length=max_sequence_length,
        )

        self._guidance_scale = guidance_scale
        self._attention_kwargs = attention_kwargs
        self._current_timestep = None
        self._interrupt = False

        # 2. Define call parameters
        if prompt is not None and isinstance(prompt, str):
            batch_size = 1
        elif prompt is not None and isinstance(prompt, list):
            batch_size = len(prompt)
        else:
            batch_size = prompt_embeds.shape[0]

        device = self._execution_device
        # 3. Preprocess image
        if image is not None and not (isinstance(image, torch.Tensor) and image.size(1) == self.latent_channels):
            image = self.image_processor.resize(image, calculated_height, calculated_width)
            prompt_image = image
            image = self.image_processor.preprocess(image, calculated_height, calculated_width)
            image = image.unsqueeze(2)

        has_neg_prompt = negative_prompt is not None or (
            negative_prompt_embeds is not None and negative_prompt_embeds_mask is not None
        )

        if true_cfg_scale > 1 and not has_neg_prompt:
            logger.warning(
                f"true_cfg_scale is passed as {true_cfg_scale}, but classifier-free guidance is not enabled since no negative_prompt is provided."
            )
        elif true_cfg_scale <= 1 and has_neg_prompt:
            logger.warning(
                " negative_prompt is passed but classifier-free guidance is not enabled since true_cfg_scale <= 1"
            )

        do_true_cfg = true_cfg_scale > 1 and has_neg_prompt
        prompt_embeds, prompt_embeds_mask = self.encode_prompt(
            image=prompt_image,
            prompt=prompt,
            prompt_embeds=prompt_embeds,
            prompt_embeds_mask=prompt_embeds_mask,
            device=device,
            num_images_per_prompt=num_images_per_prompt,
            max_sequence_length=max_sequence_length,
        )
        if do_true_cfg:
            negative_prompt_embeds, negative_prompt_embeds_mask = self.encode_prompt(
                image=prompt_image,
                prompt=negative_prompt,
                prompt_embeds=negative_prompt_embeds,
                prompt_embeds_mask=negative_prompt_embeds_mask,
                device=device,
                num_images_per_prompt=num_images_per_prompt,
                max_sequence_length=max_sequence_length,
            )

        # 4. Prepare latent variables
        num_channels_latents = self.transformer.config.in_channels // 4
        latents, image_latents = self.prepare_latents(
            image,
            batch_size * num_images_per_prompt,
            num_channels_latents,
            height,
            width,
            prompt_embeds.dtype,
            device,
            generator,
            latents,
        )
        img_shapes = [
            [
                (1, height // self.vae_scale_factor // 2, width // self.vae_scale_factor // 2),
                (1, calculated_height // self.vae_scale_factor // 2, calculated_width // self.vae_scale_factor // 2),
            ]
        ] * batch_size
        zsrc = image_latents.clone()

        # resize zsrc if size is different from z0t.
        if zsrc.shape != latents.shape:
            img_zsrc = self._unpack_latents(zsrc, calculated_height, calculated_width, self.vae_scale_factor)[:,:,0,...]
            img_zsrc = torch.nn.functional.interpolate(
                img_zsrc, size=(height//self.vae_scale_factor, width//self.vae_scale_factor), mode="nearest").unsqueeze(2)
            resized_zsrc = self._pack_latents(img_zsrc, img_zsrc.shape[0], img_zsrc.shape[1], img_zsrc.shape[3], img_zsrc.shape[4])
        else:
            resized_zsrc = zsrc.clone()
        
        drop_image_latents = image_latents.clone()

        # 5. Prepare timesteps
        sigmas = np.linspace(1.0, 1 / num_inference_steps, num_inference_steps) if sigmas is None else sigmas
        image_seq_len = latents.shape[1]
        mu = calculate_shift(
            image_seq_len,
            self.scheduler.config.get("base_image_seq_len", 256),
            self.scheduler.config.get("max_image_seq_len", 4096),
            self.scheduler.config.get("base_shift", 0.5),
            self.scheduler.config.get("max_shift", 1.15),
        )
        timesteps, num_inference_steps = retrieve_timesteps(
            self.scheduler,
            num_inference_steps,
            device,
            sigmas=sigmas,
            mu=mu,
        )
        num_warmup_steps = max(len(timesteps) - num_inference_steps * self.scheduler.order, 0)
        self._num_timesteps = len(timesteps)

        # handle guidance
        if self.transformer.config.guidance_embeds and guidance_scale is None:
            raise ValueError("guidance_scale is required for guidance-distilled model.")
        elif self.transformer.config.guidance_embeds:
            guidance = torch.full([1], guidance_scale, device=device, dtype=torch.float32)
            guidance = guidance.expand(latents.shape[0])
        elif not self.transformer.config.guidance_embeds and guidance_scale is not None:
            logger.warning(
                f"guidance_scale is passed as {guidance_scale}, but ignored since the model is not guidance-distilled."
            )
            guidance = None
        elif not self.transformer.config.guidance_embeds and guidance_scale is None:
            guidance = None

        if self.attention_kwargs is None:
            self._attention_kwargs = {}

        txt_seq_lens = prompt_embeds_mask.sum(dim=1).tolist() if prompt_embeds_mask is not None else None
        negative_txt_seq_lens = (
            negative_prompt_embeds_mask.sum(dim=1).tolist() if negative_prompt_embeds_mask is not None else None
        )

        # 6. Denoising loop
        ratios = []
        filled_regions = []
        keep_idx = None
        self.scheduler.set_begin_index(0)
        stime = time.time()
        with self.progress_bar(total=num_inference_steps) as progress_bar:
            for i, t in enumerate(timesteps):
                if self.interrupt:
                    continue

                self._current_timestep = t

                latent_model_input = latents
                if i > drop_start-1:
                    if image_latents is not None:
                        latent_model_input = torch.cat([latents, drop_image_latents], dim=1)
                else:
                    if image_latents is not None:
                        latent_model_input = torch.cat([latents, image_latents], dim=1)

                # broadcast to batch dimension in a way that's compatible with ONNX/Core ML
                timestep = t.expand(latents.shape[0]).to(latents.dtype)
                with self.transformer.cache_context("cond"):
                    noise_pred = self.transformer(
                        hidden_states=latent_model_input,
                        timestep=timestep / 1000,
                        guidance=guidance,
                        encoder_hidden_states_mask=prompt_embeds_mask,
                        encoder_hidden_states=prompt_embeds,
                        img_shapes=img_shapes,
                        txt_seq_lens=txt_seq_lens,
                        attention_kwargs=self.attention_kwargs,
                        return_dict=False,
                        keep_idx=keep_idx,
                    )[0]
                    noise_pred = noise_pred[:, : latents.size(1)]

                if do_true_cfg:
                    with self.transformer.cache_context("uncond"):
                        neg_noise_pred = self.transformer(
                            hidden_states=latent_model_input,
                            timestep=timestep / 1000,
                            guidance=guidance,
                            encoder_hidden_states_mask=negative_prompt_embeds_mask,
                            encoder_hidden_states=negative_prompt_embeds,
                            img_shapes=img_shapes,
                            txt_seq_lens=negative_txt_seq_lens,
                            attention_kwargs=self.attention_kwargs,
                            return_dict=False,
                            keep_idx=keep_idx,
                        )[0]
                    neg_noise_pred = neg_noise_pred[:, : latents.size(1)]
                    comb_pred = neg_noise_pred + true_cfg_scale * (noise_pred - neg_noise_pred)

                    cond_norm = torch.norm(noise_pred, dim=-1, keepdim=True)
                    noise_norm = torch.norm(comb_pred, dim=-1, keepdim=True)
                    noise_pred = comb_pred * (cond_norm / noise_norm)

                # compute the previous noisy sample x_t -> x_t-1
                latents_dtype = latents.dtype
                if i > drop_start-1:
                    if self.scheduler.step_index is None:
                        self.scheduler._init_step_index(timestep)
                    ###################################
                    sigma_idx = self.scheduler.step_index
                    sigma = self.scheduler.sigmas[sigma_idx]
                    sigma_next = self.scheduler.sigmas[sigma_idx + 1]

                    z0t = latents - sigma * noise_pred
                    z1t = latents + (1-sigma) * noise_pred

                    if drop_method == "random":
                        num_tokens = image_latents.shape[1]

                        if drop_ratios is not None:
                            num_to_keep = int(num_tokens * (1-drop_ratios[i-drop_start]))
                        else:
                            num_to_keep = int(num_tokens * (1-drop_ratio))

                        keep_idx = torch.randperm(num_tokens)[:num_to_keep]
                        keep_idx = torch.sort(keep_idx).values.to(image_latents.device)
                        drop_image_latents = image_latents[:, keep_idx, :]

                    elif drop_method == "token_drop":
                        vals = (z0t - resized_zsrc).abs()
                        diff_map = self._unpack_latents(vals, height, width, self.vae_scale_factor)[:,:,0,...]
                        diff_map = gaussian_blur(diff_map, kernel_size=kernel_size, sigma=1.0).unsqueeze(2)
                        
                        vals = self._pack_latents(
                            diff_map,
                            diff_map.shape[0],
                            diff_map.shape[1],
                            diff_map.shape[3],
                            diff_map.shape[4]
                        )
                        val_shape = vals.shape
                        vals = vals.mean(dim=-1)

                        # apply Triangle thresholding
                        # TODO: can we implement this in pytorch for gpu support?
                        vals_np = vals.float().cpu().numpy().flatten()
                        min_ = vals_np.min()
                        max_ = vals_np.max()
                        norm_S = (vals_np - min_) / (max_ - min_)
                        norm_S_u8 = (norm_S * 255).astype(np.uint8)
                        thres, _ = cv2.threshold(norm_S_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_TRIANGLE)

                        thres = thres / 255.0
                        std = norm_S.std()
                        thres = thres - omega * std



                        norm_S_torch = torch.from_numpy(norm_S).to(device)
                        resized_norm = norm_S_torch.unsqueeze(0).unsqueeze(-1).repeat(vals_shape[0], 1, vals_shape[2])
                        resized_norm = self._unpack_latents(
                            resized_norm,
                            height,
                            width,
                            self.vae_scale_factor
                        )[:,:,0,...]
                        resized_norm = torch.nn.functional.interpolate(
                            resized_norm,
                            size=(calculated_height//self.vae_scale_factor, calculated_width//self.vae_scale_factor),
                            mode="nearest"
                        ).unsqueeze(2)
                        resized_norm = self._pack_latents(
                            resized_norm,
                            resized_norm.shape[0],
                            resized_norm.shape[1],
                            resized_norm.shape[3],
                            resized_norm.shape[4]
                        )
                        
                        keep_idx = (resized_norm > thres).nonzero(as_tuple=False)[:, 1].unique()
                        drop_image_latents = image_latents[:, keep_idx, :]

                        other_indices = (norm_S_torch <= thres).nonzero(as_tuple=False).flatten()

                        # row = other_indices // 64
                        # col = other_indices % 64
                        # region = torch.zeros((64, 64))
                        # region[row, col] = 1
                        # filled_region = region
                        
                        # ratios.append(filled_region.mean().item())
                        # filled_regions.append(region)
                        
                        z0t[:, other_indices, :] = sigma/(1+sigma) * zsrc[:, other_indices, :] + 1/(1+sigma) * z0t[:, other_indices, :] 

                    latents = (1-sigma_next) * z0t + sigma_next * z1t
                    self.scheduler._step_index += 1
      
                else:
                    # full token inference
                    latents = self.scheduler.step(noise_pred, t, latents, return_dict=False)[0]

                if latents.dtype != latents_dtype:
                    if torch.backends.mps.is_available():
                        # some platforms (eg. apple mps) misbehave due to a pytorch bug: https://github.com/pytorch/pytorch/pull/99272
                        latents = latents.to(latents_dtype)

                if callback_on_step_end is not None:
                    callback_kwargs = {}
                    for k in callback_on_step_end_tensor_inputs:
                        callback_kwargs[k] = locals()[k]
                    callback_outputs = callback_on_step_end(self, i, t, callback_kwargs)

                    latents = callback_outputs.pop("latents", latents)
                    prompt_embeds = callback_outputs.pop("prompt_embeds", prompt_embeds)

                # call the callback, if provided
                if i == len(timesteps) - 1 or ((i + 1) > num_warmup_steps and (i + 1) % self.scheduler.order == 0):
                    progress_bar.update()

                if XLA_AVAILABLE:
                    xm.mark_step()

        total_time = time.time() - stime
        self._current_timestep = None

        if output_type == "latent":
            image = latents
        else:
            latents = self._unpack_latents(latents, height, width, self.vae_scale_factor)
            latents = latents.to(self.vae.dtype)
            latents_mean = (
                torch.tensor(self.vae.config.latents_mean)
                .view(1, self.vae.config.z_dim, 1, 1, 1)
                .to(latents.device, latents.dtype)
            )
            latents_std = 1.0 / torch.tensor(self.vae.config.latents_std).view(1, self.vae.config.z_dim, 1, 1, 1).to(
                latents.device, latents.dtype
            )
            latents = latents / latents_std + latents_mean
            image = self.vae.decode(latents, return_dict=False)[0][:, :, 0]
            image = self.image_processor.postprocess(image, output_type=output_type)

        # Offload all models
        self.maybe_free_model_hooks()

        if not return_dict:
            if drop_method == "token_drop":
                return (image, ratios, filled_regions, total_time)
            else:
                return (image, total_time)

        return QwenImagePipelineOutput(images=image)
