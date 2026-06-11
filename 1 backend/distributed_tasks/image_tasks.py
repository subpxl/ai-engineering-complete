from celery import Celery 
from PIL import Image
import os

app = Celery(
    "image_tasks",
     broker="redis://localhost:6379/0",
    backend="redis://localhost:6379/0"   
)

app.conf.task_default_queue = 'image_queue'

@app.task
def resize_image(input_path, output_path, width, height):


    img = Image.open(input_path)
    img = img.resize((width,height))
    img.save(output_path)

    return {
        "status":"success",
        "output_path":output_path,
        "size":[width,height]
    }

@app.task
def convert_to_grayscale(input_path,output_path):

    img = Image.open(input_path)
    gray = img.convert("L")
    gray.save(output_path)

    return {
        "status":"success",
        "output_path":output_path
    }

@app.task
def get_image_info(image_path):
    """
    Return basic metadata about an image.
    """

    img = Image.open(image_path)

    return {
        "filename": os.path.basename(image_path),
        "format": img.format,
        "width": img.width,
        "height": img.height,
        "mode": img.mode
    }