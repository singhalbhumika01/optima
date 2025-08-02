import time, json
import torch
import re
from PIL import Image, ImageDraw
from transformers import AutoModelForImageTextToText, AutoProcessor
from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

# --- Load Model & Processor ---
model_id = "Hcompany/Holo1-3B"

print("🔄 Loading model and processor...")
model = AutoModelForImageTextToText.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16,
    trust_remote_code=True
).to("cuda")

processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
print("✅ Model loaded.")

def ask_holo(instruction, image_path):
    start=time.time()
    MAX_SIZE = (1024, 1024)
    image = Image.open(image_path).convert("RGB")

    resized_height, resized_width = smart_resize(
        image.height,
        image.width,
        factor=processor.image_processor.patch_size * processor.image_processor.merge_size,
        min_pixels=processor.image_processor.min_pixels,
        max_pixels=processor.image_processor.max_pixels,
    )
    image_resized = image.resize((resized_width, resized_height), resample=Image.Resampling.LANCZOS)

    guidelines = (
        "Localize an element on the GUI image according to my instructions "
        "and respond only in this exact format: Box(x1, y1, x2, y2). "
        "Do not reply with anything else — no lists, explanations, or Click(x, y). "
        "Only output one bounding box in Box(x1, y1, x2, y2) format.",
        "Always provide complete box coordinates from start to end",
        "Give the perfect rectangle coordinates"
    )
    prompt = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_resized},  # Correct image type content
                {"type": "text", "text": f"{guidelines}\n{instruction}"}  # Correct text type content
            ]
        }
    ]
    print("🔍 Running inference...")

    text_prompt = processor.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
    #print(text_prompt)
    inputs = processor(
        text=[text_prompt],
        images=[image_resized],
        padding=True,
        return_tensors="pt"
    ).to(model.device)

    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=128, do_sample=False)

    generated_ids_trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
    output_text = processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]

    print(f"🧠 Model Output: {output_text}")
    print("Time:",time.time()-start)
    match = None
    output_type = None

    match = re.search(r"Box\((\d+),\s*(\d+),\s*(\d+),\s*(\d+)\)", output_text)
    if match:
        output_type = "full_box"
    else:
        match = re.search(r"\[(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\]", output_text)
        if match:
            output_type = "list_box"
        else:
            match = re.search(r"Box\((\d+),\s*(\d+)\)", output_text)
            if match:
                output_type = "click_point"

    draw = ImageDraw.Draw(image_resized)

    if output_type in ["full_box", "list_box"]:
        x1, y1, x2, y2 = map(int, match.groups())
        print(f"✅ Box predicted: ({x1}, {y1}) to ({x2}, {y2})")
        draw.rectangle((x1, y1, x2, y2), outline="red", width=3)
        image_resized.save(image_path.split('.png')[0] + "output_with_box.png")
        print("🖼️ Saved: output_with_box.png")
        return [x1, y1, x2, y2]

    elif output_type == "click_point":
        x, y = map(int, match.groups())
        print(f"✅ Click predicted at: ({x}, {y})")
        radius = 10
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), outline="blue", width=3)
        x1, y1, x2, y2 = x - radius, y - radius, x + radius, y + radius
        image_resized.save(image_path.split('.png')[0] + "output_with_click.png")
        print("🖼️ Saved: output_with_click.png")
        return [x1, y1, x2, y2]

    else:
        print(f"⚠️ Could not parse box or click coordinates from model output: {output_text}")
        return None


def ask_holo_full_screen(image_path):
    start=time.time()
    MAX_SIZE = (1024, 1024)
    image = Image.open(image_path).convert("RGB")

    resized_height, resized_width = smart_resize(
        image.height,
        image.width,
        factor=processor.image_processor.patch_size * processor.image_processor.merge_size,
        min_pixels=processor.image_processor.min_pixels,
        max_pixels=processor.image_processor.max_pixels,
    )
    image_resized = image.resize((resized_width, resized_height), resample=Image.Resampling.LANCZOS)

    guidelines = (
        "Localize the full screen area on the GUI image and respond only in this exact format: Box(x1, y1, x2, y2)."
        "Only output one bounding box in Box(x1, y1, x2, y2) format. "
        "Do not reply with anything else — no lists, explanations, or Click(x, y). "
        "Always provide complete box coordinates from the top-left corner to the bottom-right corner of the full screen.",
        "Give the perfect rectangle coordinates that fully encompass the visible screen area"
    )
    prompt = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_resized},  # Correct image type content
                {"type": "text", "text": f"{guidelines}"}  # Correct text type content
            ]
        }
    ]
    print("🔍 Running inference...")

    text_prompt = processor.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
    #print(text_prompt)
    inputs = processor(
        text=[text_prompt],
        images=[image_resized],
        padding=True,
        return_tensors="pt"
    ).to(model.device)

    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=128, do_sample=False)

    generated_ids_trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
    output_text = processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]

    print(f"🧠 Model Output: {output_text}")
    print("Time:",time.time()-start)
    match = None
    output_type = None

    match = re.search(r"Box\((\d+),\s*(\d+),\s*(\d+),\s*(\d+)\)", output_text)
    if match:
        output_type = "full_box"
    else:
        match = re.search(r"\[(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\]", output_text)
        if match:
            output_type = "list_box"
        else:
            match = re.search(r"Box\((\d+),\s*(\d+)\)", output_text)
            if match:
                output_type = "click_point"

    draw = ImageDraw.Draw(image_resized)

    if output_type in ["full_box", "list_box"]:
        x1, y1, x2, y2 = map(int, match.groups())
        print(f"✅ Box predicted: ({x1}, {y1}) to ({x2}, {y2})")
        draw.rectangle((x1, y1, x2, y2), outline="red", width=3)
        image_resized.save(image_path.split('.png')[0] + "output_with_box.png")
        print("🖼️ Saved: output_with_box.png")
        return [x1, y1, x2, y2]

    elif output_type == "click_point":
        x, y = map(int, match.groups())
        print(f"✅ Click predicted at: ({x}, {y})")
        radius = 10
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), outline="blue", width=3)
        x1, y1, x2, y2 = x - radius, y - radius, x + radius, y + radius
        image_resized.save(image_path.split('.png')[0] + "output_with_click.png")
        print("🖼️ Saved: output_with_click.png")
        return [x1, y1, x2, y2]

    else:
        print(f"⚠️ Could not parse box or click coordinates from model output: {output_text}")
        return None


def validator(image_before_path, image_after_path, action_description, output_description):
    if output_description is None:
        return 'success'
    start=time.time()
    MAX_SIZE = (1024, 1024)

    image_before = Image.open(image_before_path).convert("RGB")
    image_before.thumbnail(MAX_SIZE, Image.Resampling.LANCZOS)


    image_after = Image.open(image_after_path).convert("RGB")
    image_after.thumbnail(MAX_SIZE, Image.Resampling.LANCZOS)

    validation_prompt_text = (f"Here are two images. The first image shows a screen before an action, and the second image shows"
        f"the screen after the action. "
        f"The action performed was: '{action_description}'. "
        f"You must verify if Image 2 shows: '{output_description}'."
        f"Does the second image show the correct result of this action? Please answer with 'Success' if it is correct, or 'Failure'. if it is not based on the output: '{output_description}'."
        f"Reply only with 'success' or 'failure'"
        f"Response will be success in case action which was performed was 'captcha solving' and captcha is no longer visible"
    )


    print(validation_prompt_text)
    prompt = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Image 1 (Before Action):"},
                {"type": "image", "image": image_before},
                {"type": "text", "text": "Image 2 (After Action):"},
                {"type": "image", "image": image_after},
                {"type": "text", "text": validation_prompt_text}
            ]
        }
    ]
    print("🔍 Running action validation inference...")
    text_prompt = processor.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
    inputs = processor(
        text=[text_prompt],
        images=[image_before, image_after],
        padding=True,
        return_tensors="pt"
    ).to(model.device)
    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=128, do_sample=False)

    generated_ids_trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
    output_text = processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]

    print(f"🧠 Validation Output: {output_text}")
    print(time.time()-start)
    return output_text

def validator_success(image_before_path, image_after_path, action_description, output_description=''):
    if output_description is None:
        return 'success'
    start=time.time()
    MAX_SIZE = (1024, 1024)

    image_before = Image.open(image_before_path).convert("RGB")
    image_before.thumbnail(MAX_SIZE, Image.Resampling.LANCZOS)


    image_after = Image.open(image_after_path).convert("RGB")
    image_after.thumbnail(MAX_SIZE, Image.Resampling.LANCZOS)
    value = f"The second image MUST have the output response - {output_description}. Only then it is success, else failure" if output_description!='' else ''

    validation_prompt_text = (f"Here are two images. The first image shows a screen before an action, and the second image shows"
    f"the screen after the action. "
    f"The action performed was: '{action_description}'. "
    f"You must verify if action was successful: '{output_description}'."
    f"Does the second image show the correct result of this action? Please answer with 'Success' if it is correct, or 'Failure'. if it is not based on the output: '{output_description}'."
    f"{value} \n. Reply only with 'success' or 'failure'. "
    f"Response will be success in case action which was performed was 'captcha solving' and captcha is no longer visible"
    )


    print(validation_prompt_text)
    prompt = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Image 1 (Before Action):"},
                {"type": "image", "image": image_before},
                {"type": "text", "text": "Image 2 (After Action):"},
                {"type": "image", "image": image_after},
                {"type": "text", "text": validation_prompt_text}
            ]
        }
    ]
    print("🔍 Running action validation inference...")
    text_prompt = processor.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
    inputs = processor(
        text=[text_prompt],
        images=[image_before, image_after],
        padding=True,
        return_tensors="pt"
    ).to(model.device)
    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=128, do_sample=False)

    generated_ids_trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
    output_text = processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]

    print(f"🧠 Validation Output: {output_text}")
    print(time.time()-start)
    return output_text


def ask_holo_planning_module(instruction, image_path):
    start=time.time()
    MAX_SIZE = (1024, 1024)
    image = Image.open(image_path).convert("RGB")

    resized_height, resized_width = smart_resize(
        image.height,
        image.width,
        factor=processor.image_processor.patch_size * processor.image_processor.merge_size,
        min_pixels=processor.image_processor.min_pixels,
        max_pixels=processor.image_processor.max_pixels,
    )
    image_resized = image.resize((resized_width, resized_height), resample=Image.Resampling.LANCZOS)

    guidelines = (
        """As an autonomous web agent, your primary objective is to execute a user's task by interacting with a web page. You must analyze the current page content and the user's instructions to determine the most logical sequence of actions.

Here are the actions you can perform:

click: Interact with an element on the page.

type: Input text into a form field or text area.

press: Simulate pressing a specific key.

scroll: Navigate the page vertically.

Your response must be a JSON array of planned actions. Each action object must contain the following keys, with None used for irrelevant keys:

step_number: A sequential integer for each action.

action: The type of action (click, type, press, scroll).

target: A unique identifier for the element to interact with (e.g., id, name, aria-label). If no element is targeted (like with press or scroll), set this to None.

target_description: A concise, human-readable description of the target (e.g., "Submit Order Button," "Email Address Field").

text_to_type: The specific text to input, only for the type action.

key_to_press: The key to simulate, only for the press action (e.g., "Enter," "Escape").

scroll_direction: The direction to scroll (up or down), only for the scroll action.

scroll_amount: The number of pixels to scroll, only for the scroll action.

If the task is completed or cannot be solved with the available actions, return an empty JSON array [].

JSON Format:

[
  {
    "step_number": 1,
    "action": "click",
    "target": "login-button",
    "target_description": "The button to submit login details",
    "text_to_type": null,
    "key_to_press": null,
    "scroll_direction": null,
    "scroll_amount": null
  },
  {
    "step_number": 2,
    "action": "type",
    "target": "username-field",
    "target_description": "Input field for the username",
    "text_to_type": "user123",
    "key_to_press": null,
    "scroll_direction": null,
    "scroll_amount": null
  }
]
"""
    )
    prompt = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_resized},  # Correct image type content
                {"type": "text", "text": f"{guidelines}\n{instruction}"}  # Correct text type content
            ]
        }
    ]
    print("🔍 Running inference...")

    text_prompt = processor.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
    #print(text_prompt)
    inputs = processor(
        text=[text_prompt],
        images=[image_resized],
        padding=True,
        return_tensors="pt"
    ).to(model.device)

    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=128, do_sample=False)

    generated_ids_trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
    output_text = processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]

    print(f"🧠 Model Output: {output_text}")
    print("Time:",time.time()-start)
    return json.loads(output_text)
