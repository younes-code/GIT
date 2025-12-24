# # from transformers import AutoProcessor, AutoModelForCausalLM
# # from PIL import Image

# # # Load processor and model
# # processor = AutoProcessor.from_pretrained("microsoft/git-base-coco")
# # model = AutoModelForCausalLM.from_pretrained("microsoft/git-base-coco")

# # # Define the path to your image file
# # image_path = "test.jpg"

# # # Load the image
# # image = Image.open(image_path)

# # # Prepare the image inputs
# # pixel_values = processor(images=image, return_tensors="pt").pixel_values

# # # Generate captions
# # generated_ids = model.generate(pixel_values=pixel_values, max_length=50)
# # generated_caption = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
# # print("Generated caption:", generated_caption)

# import os
# import re
# import torch
# from PIL import Image
# from transformers import AutoProcessor, AutoModelForCausalLM

# def extract_frame_number(filename):
#     """
#     Extracts the numerical part from a filename.

#     Args:
#         filename (str): The input filename.

#     Returns:
#         int: Extracted numerical part or float('inf') if not found.
#     """
#     # Extract numerical part from the filename
#     match = re.search(r'\d+', filename)
#     return int(match.group()) if match else float('inf')

# def generate_caption(model, processor, img_path):
#     """
#     Generates a caption for the given image using the provided model and processor.

#     Args:
#         model (AutoModelForCausalLM): The image captioning model.
#         processor (AutoProcessor): The image processor.
#         img_path (str): The path to the input image.

#     Returns:
#         str: The generated caption.
#     """
#     # Load the image
#     image = Image.open(img_path)

#     # Prepare the image inputs
#     pixel_values = processor(images=image, return_tensors="pt").pixel_values

#     # Generate captions
#     generated_ids = model.generate(pixel_values=pixel_values, max_length=50)
#     generated_caption = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    
#     return generated_caption

# def main(ucf_path, save_path, skip_frames=270):
#     """
#     Main function to process frames, generate captions, and save them to a text file.

#     Args:
#         ucf_path (str): The path to the UCF dataset directory.
#         save_path (str): The path to the output captions text file.
#         skip_frames (int): Number of frames to skip between generating captions 90 by default.

#     Returns:
#         None
#     """
#     # Load Microsoft Git model and processor
#     processor = AutoProcessor.from_pretrained("microsoft/git-base-coco")
#     model = AutoModelForCausalLM.from_pretrained("microsoft/git-base-coco")

#     # Loop through all subdirectories in the UCF directory
#     for root, dirs, files in os.walk(ucf_path):
#         # Sort the files based on extracted numerical parts
#         files.sort(key=extract_frame_number)

#         frame_count = 0
#         generate_caption_flag = True

#         for file in files:
#             if file.lower().endswith(('.png', '.jpg', '.jpeg', '.gif', '.bmp')):
#                 img_path = os.path.join(root, file)

#                 if generate_caption_flag:
#                     print(f"Generating caption for frame: {file}")

#                     # Generate caption for the current image
#                     caption = generate_caption(model, processor, img_path)

#                     # Extract the frame number from the filename
#                     frame_name = os.path.splitext(file)[0]  # Remove extension
#                     frame_number = frame_name.split('_', 1)[-1]

#                     # Save the caption to a text file
#                     with open(save_path, 'a') as file:
#                         file.write(f'{os.path.basename(os.path.dirname(img_path))}/{frame_number} ## {caption}\n')

#                     generate_caption_flag = False

#                 # Increment the frame counter
#                 frame_count += 1

#                 # If the specified number of frames have been processed, reset the counter
#                 if frame_count >= skip_frames:
#                     frame_count = 0
#                     generate_caption_flag = True

# if __name__ == "__main__":
#     ucf_directory = '../Datasets/XD-Violance/XD_Violance_frames/'
#     captions_save_path = 'XD_Violance_captions.txt'

#     main(ucf_directory, captions_save_path)

import os
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForCausalLM, BitsAndBytesConfig
import time
import gc

def generate_caption(model, processor, img_path, device):
    """
    Generates a caption for the given image and measures processing time.
    
    Args:
        model: GIT model for caption generation.
        processor: GIT processor for image preprocessing.
        img_path: Path to the input image.
        device: Device for inference (e.g., "cuda").
    
    Returns:
        tuple: (caption, time_taken in seconds).
    """
    img_name = os.path.basename(img_path)
    raw_image = Image.open(img_path).convert('RGB')
    
    # Start timing
    start_time = time.time()
    
    inputs = processor(images=raw_image, return_tensors="pt").to(device)
    
    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_length=50)
    
    generated_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
    
    # End timing
    time_taken = time.time() - start_time
    
    # Cleanup
    del inputs, generated_ids
    torch.cuda.empty_cache()
    gc.collect()
    
    result = f'{os.path.basename(os.path.dirname(img_path))}/{img_name} ## {generated_text}\n'
    return result, time_taken

def main(ucf_path, save_path, max_frames=5):
    """
    Processes a sample of frames to estimate average caption generation time.
    
    Args:
        ucf_path: Path to directory containing frame images.
        save_path: Path to save the generated captions.
        max_frames: Maximum number of frames to process for timing estimation.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Configure quantization
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        llm_int8_enable_fp32_cpu_offload=True,
        bnb_4bit_compute_dtype=torch.float32
    )
    
    # Load GIT processor and model
    print("Loading GIT model...")
    processor = AutoProcessor.from_pretrained("microsoft/git-large-coco")
    model = AutoModelForCausalLM.from_pretrained(
        "microsoft/git-large-coco",
        quantization_config=bnb_config,
        device_map="auto"
    )
    
    # Initialize timing and frame counter
    times = []
    processed_frames = 0
    
    # Process frames
    for root, _, files in os.walk(ucf_path):
        for file in files:
            if file.lower().endswith(('.png', '.jpg', '.jpeg', '.gif', '.bmp')):
                img_path = os.path.join(root, file)
                
                print(f"Processing frame: {img_path}")
                caption, time_taken = generate_caption(model, processor, img_path, device)
                
                # Save caption
                with open(save_path, 'a') as f:
                    f.write(caption)
                
                print(f"Caption: {caption.strip()}")
                print(f"Time for this frame: {time_taken:.2f} seconds")
                
                times.append(time_taken)
                processed_frames += 1
                
                # Stop after max_frames
                if processed_frames >= max_frames:
                    break
            if processed_frames >= max_frames:
                break
        if processed_frames >= max_frames:
            break
    
    # Calculate and display average time
    if processed_frames > 0:
        total_time = sum(times)
        avg_time = total_time / processed_frames
        print(f"\nProcessed {processed_frames} frames in {total_time:.2f} seconds")
        print(f"Average time per frame: {avg_time:.2f} seconds")
    else:
        print("No frames processed.")
    
    # Final cleanup
    del model, processor
    torch.cuda.empty_cache()
    gc.collect()

if __name__ == "__main__":
    ucf_directory = '../Datasets/XD-Violance/XD_Violance_frames/'  # Adjust to your frame directory
    captions_save_path = 'git_test_caption.txt'  # Unique output file
    main(ucf_directory, captions_save_path, max_frames=5)