from image_tasks import resize_image
import os 

input_folder ="input"
output_folder ="output"

tasks =[]

os.makedirs(output_folder, exist_ok=True)



for filename in os.listdir(input_folder):
    
    if filename.lower().endswith((".jpg",".jpeg",".png")):

        input_path = os.path.join(input_folder, filename)
        output_path = os.path.join(output_folder, filename)

        result = resize_image.delay(
            input_path,
            output_path,
            300,
            300
        )

        tasks.append(result)

        print("task submitted id ", filename, result.id)

for task in tasks:
    print(task.get())
# print(result.get(timeout=30))