# TokenDrop: Efficient Image Editing by Source Token Drop with Consistency Regularization


![Main](asset/main.png)

## Abstract
- Text-based image editing has recently been reinterpreted in large **multimodal transformers** as conditional generation, where source image tokens are added to the input sequence.

- While effective, this design introduces substantial **computational overhead** in attention layers.

- To mitigate this drawback, we present an efficient text-based image editing method called **TokenDrop** by adaptively dropping source tokens and introducing source-consistency regularization.

- Across FluxKontext and Qwen-Image-Edit, our training-free method achieves an average 22.4% inference speed improvement on PIEBench while better preserving non-edited regions. It delivers up to 1.8x speedup at 1024 resolution and 2x at 2048 resolution.

## Quick Start

#### Environment setup
After cloning this repository, run:

```bash
conda create -n tokendrop python==3.10
conda activate tokendrop
pip install -r requirements.txt
```

#### FluxKontext
```bash
python edit_flux.py --image_path samples/src_img.png --instruction "Make the frame of the bike rusty" --project_dir fluxkontext_tokendrop
```

#### Qwen-Image-Edit
```bash
python edit_qwen_image_edit.py --image_path samples/src_img.png --instruction "Make the frame of the bike rusty" --project_dir qwen_tokendrop
```


## Arguments

Below are the main arguments supported by the editing scripts (`edit_flux.py` and `edit_qwen_image_edit.py`):

- `--project_dir`: Path to the directory where outputs will be saved. Default: `output`.
- `--image_path`: Path to the input image to be edited.
- `--instruction`: Text prompt describing the desired edit.
- `--resolution`: Resolution (height/width) to which the input image will be resized. Default: `1024`.

**TokenDrop-specific arguments:**
- `--drop_method`: Method for dropping tokens. Options: `token_drop`, `random`. Default: `token_drop`.
- `--drop_ratio`: Ratio of tokens to drop (used for `random` method or as a maximum for adaptive drop). Default: `0.0`.
- `--drop_start`: Timestep (iteration) after which token dropping begins. Default: `2` (FluxKontext) or `4` (Qwen).
- `--omega`: Controls the threshold for token dropping (used in adaptive drop). Default: `0.0`.
- `--kernel_size`: Kernel size for Gaussian blur in difference map computation. Default: `11`.
- `--num_inference_steps`: Number of denoising steps during editing. Default: `28` (FluxKontext) or `50` (Qwen).

You can adjust these arguments to control the editing behavior, speed, and quality. For example, increasing `drop_ratio` or starting drop earlier (`drop_start`) can speed up inference but may affect edit quality. The `omega` parameter can be tuned for more or less aggressive token dropping.



## Citation
If you find this project helpful, please consider citing it.
```
TBA
```