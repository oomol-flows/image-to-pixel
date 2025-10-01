#region generated meta
import typing
class Inputs(typing.TypedDict):
    input_image: str
    pixel_size: float
    color_reduction: float
    output_path: str
class Outputs(typing.TypedDict):
    output_image: typing.NotRequired[str]
    success: typing.NotRequired[bool]
#endregion

from oocana import Context
from PIL import Image, ImageDraw
import numpy as np
from sklearn.cluster import KMeans
import os

def main(params: Inputs, context: Context) -> Outputs:
    """
    Convert an image to pixel art style with customizable parameters

    Args:
        params: Input parameters containing image path, pixel size, color reduction, and output path
        context: OOMOL context object

    Returns:
        Output dictionary with generated image path and success status
    """
    try:
        # Load the input image
        input_path = params["input_image"]
        pixel_size = int(params["pixel_size"])
        num_colors = int(params["color_reduction"])
        output_path = params["output_path"]

        if not os.path.exists(input_path):
            raise ValueError(f"Input image file not found: {input_path}")

        # Open and process the image
        original_image = Image.open(input_path)

        # Convert to RGB if necessary
        if original_image.mode != 'RGB':
            original_image = original_image.convert('RGB')

        # Step 1: Reduce image size for pixelation effect
        original_width, original_height = original_image.size

        # Calculate new dimensions based on pixel size
        small_width = max(1, original_width // pixel_size)
        small_height = max(1, original_height // pixel_size)

        # Resize to small size using nearest neighbor (sharp edges)
        small_image = original_image.resize((small_width, small_height), Image.NEAREST)

        # Step 2: Color quantization using K-means clustering
        # Convert image to numpy array
        img_array = np.array(small_image)
        img_data = img_array.reshape(-1, 3)

        # Apply K-means clustering for color reduction
        kmeans = KMeans(n_clusters=min(num_colors, len(np.unique(img_data, axis=0))),
                       random_state=42, n_init=10)
        kmeans.fit(img_data)

        # Replace colors with cluster centers
        quantized_data = kmeans.cluster_centers_[kmeans.labels_]
        quantized_image_array = quantized_data.reshape(img_array.shape).astype(np.uint8)

        # Convert back to PIL Image
        quantized_image = Image.fromarray(quantized_image_array)

        # Step 3: Scale back up to original size (or desired output size)
        # Use nearest neighbor to maintain sharp pixel edges
        pixel_art = quantized_image.resize((original_width, original_height), Image.NEAREST)

        # Ensure output directory exists
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        # Save the result
        # Determine format from file extension
        file_extension = os.path.splitext(output_path)[1].lower()
        if file_extension in ['.jpg', '.jpeg']:
            pixel_art.save(output_path, 'JPEG', quality=95)
        else:
            pixel_art.save(output_path, 'PNG')

        # Show preview using context.preview
        context.preview({
            "type": "image",
            "data": output_path
        })

        return {
            "output_image": output_path,
            "success": True
        }

    except Exception as e:
        # Log error and return failure status
        error_message = f"Pixel art generation failed: {str(e)}"
        print(error_message)
        raise ValueError(error_message)