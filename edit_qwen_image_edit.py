import argparse
from pathlib import Path
import torch
from PIL import Image
from torchvision import transforms
from torchvision.utils import save_image

from pipelines.qwen_image_edit_drop_fuse import QwenImageEditTokenDropPipeline

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_dir", type=Path, default="output")
    parser.add_argument("--image_path", type=Path, default="")
    parser.add_argument("--instruction", type=str, default="")
    parser.add_argument("--resolution", type=int, default=1024)

    # hyper-parameters for drop
    parser.add_argument("--drop_method", type=str, default="token_drop")
    parser.add_argument("--drop_ratio", type=float, default=0.0)
    parser.add_argument("--drop_start", type=int, default=4)
    parser.add_argument("--omega", type=float, default=0.0)
    parser.add_argument("--kernel_size", type=int, default=11)
    parser.add_argument("--num_inference_steps", type=int, default=50)
    args = parser.parse_args()

    # Create workdir
    args.project_dir.mkdir(parents=True, exist_ok=True)
    
    # Load pipeline
    device = "cuda" if torch.cuda.is_available() else "cpu"
    generator = torch.Generator(device).manual_seed(42)

    pipeline = QwenImageEditTokenDropPipeline.from_pretrained(
        "Qwen/Qwen-Image-Edit",
        torch_dtype=torch.bfloat16
    )
    pipeline = pipeline.to(torch.bfloat16)
    pipeline = pipeline.to(device)

    # load image
    tf = transforms.Compose([
        transforms.Resize(args.resolution, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.CenterCrop(args.resolution),
        transforms.ToTensor(),
    ])
    src_image = tf(Image.open(args.image_path).convert("RGB")).unsqueeze(0)

    # do editing
    inputs = {
        "image": src_image,
        "prompt": args.instruction,
        "drop_ratio": args.drop_ratio,
        "drop_method": args.drop_method,
        "drop_start": args.drop_start,
        "generator": generator,
        "omega": args.omega,
        "kernel_size": args.kernel_size,
        "true_cfg_scale": 4.0,
        "negative_prompt": " ",
        "num_inference_steps": args.num_inference_steps,
        'output_type': 'pt',
        'return_dict': False,
    }
    output = pipeline(**inputs)

    if args.drop_method == "token_drop":
        output_image, ratio, filled_regions, total_time = output
    elif args.drop_method == "random":
        output_image, total_time = output
    else:
        output_image = output

    # save
    save_image(output_image, args.project_dir / f"{args.image_path.name}", normalize=True)


if __name__ == "__main__":
    main()