import os
import random
from nltk.corpus import words
from PIL import Image, ImageDraw, ImageFont
import nltk

# # Make sure you have the required NLTK resource
nltk.download('words')

# Define the folder to store the images
output_folder = "../../data/interim/5/word_images"
os.makedirs(output_folder, exist_ok=True)

# Define image parameters
image_width, image_height = 256, 64
font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"  # Update this to the path of a TTF font on your system
font_size = 32

# Function to render words onto images
def render_word_to_image(word, image_size=(256, 64), font_path=None, font_size=32):
    # Create a blank image with white background
    img = Image.new('RGB', image_size, color=(255, 255, 255))
    draw = ImageDraw.Draw(img)

    # Use a basic font if none provided
    font = ImageFont.truetype(font_path, font_size)

    # Get the size of the word to center it
    text_width, text_height = draw.textsize(word, font=font)
    position = ((image_size[0] - text_width) // 2, (image_size[1] - text_height) // 2)

    # Draw the word onto the image
    draw.text(position, word, (0, 0, 0), font=font)  # Black color for text

    return img

