import json
import sys

def create_text_row(instruction, input, output):
    # Format the text row with the given instruction, input, and output
    text_row = f"Below is an instruction that describes a task. Write a response that appropriately completes the request. ### Instruction: {instruction} ### Input: {input if input else 'No input'} ### Output: {output}"
    return text_row

def process_json_file(file_path):
    # Open the JSON file
    with open(file_path, "r") as json_file:
        data = json.load(json_file)
        
    for item in data:
        # Generate the text row for each item
        item["text"] = create_text_row(item["instruction"], item["input"], item["output"])
        
    # Save the updated data back to the JSON file
    with open(file_path, "w") as json_file:
        json.dump(data, json_file, indent=4)

# The first argument in command line is taken as the path to JSON file
if len(sys.argv) > 1:
    json_file_path = sys.argv[1]
    process_json_file(json_file_path)
else:
    print("Please provide the path to JSON file as a command line argument.")