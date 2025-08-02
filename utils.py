import torch
import time
import json
import cv2
import numpy as np
from PIL import Image
from torchvision.transforms import ToPILImage
from ultralytics import YOLO
import easyocr
from transformers import AutoProcessor, AutoModelForCausalLM
from transformers import BlipProcessor, BlipForConditionalGeneration
import os
import json
import pickle
import hashlib
from sentence_transformers import SentenceTransformer, util
from vertexai.preview.generative_models import GenerativeModel, Part
import vertexai
import re
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from selenium import webdriver
from holo_model import *
import os

vertexai.init(project="brightcapitalapp", location="us-central1")

def ask_gemini(prompt, image_path=None, response_schema=None):
    model = GenerativeModel("gemini-2.5-flash")
    parts = [prompt]
    if image_path:
        if type(image_path) != list:
            image_path = [image_path]
        for img in image_path:
            with open(img, "rb") as f:
                img_bytes = f.read()
            parts.append(Part.from_data(data=img_bytes, mime_type="image/png"))

    if response_schema is None:
        responses = model.generate_content(
            contents=parts,
            generation_config={
                "temperature": 0,
                "top_p": 0,
                "max_output_tokens": 65535,
            }
        )
    else:
        responses = model.generate_content(
            contents=parts,
            generation_config={
                "temperature": 0,
                "top_p": 0,
                "max_output_tokens": 65535,
                "response_mime_type": "application/json", 
                "response_schema": response_schema
            }
        )


    try:
        text_response = responses.text.replace('```json', '').strip('`').strip()  # Remove triple backticks if Gemini includes them
        return text_response
    except Exception as e:
        print(f"❌ Parsing error: {e}")
        sys.exit(1)


def is_inside_range(bbox, range_box):
    return bbox[0] >= range_box[0] and bbox[1] >= range_box[1] and bbox[2] <= range_box[2] and bbox[3] <= range_box[3]


# --- Load Models ---
ocr_reader = easyocr.Reader(['en'], gpu=True)
yolo_model = YOLO("weights/icon_detect/model.pt")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# device = 'cpu'

caption_model = AutoModelForCausalLM.from_pretrained(
    "weights/icon_caption",  # or your model path
    trust_remote_code=True,
    torch_dtype=torch.float32  # ✅ use float32 instead of float16
).to(device)
caption_processor = AutoProcessor.from_pretrained("microsoft/Florence-2-base", trust_remote_code=True)
caption_model_processor = {'model': caption_model, 'processor': caption_processor}
# caption_model_id = "Salesforce/blip-image-captioning-base"
# caption_processor = BlipProcessor.from_pretrained(caption_model_id)
# caption_model = BlipForConditionalGeneration.from_pretrained(
#     caption_model_id,
#     torch_dtype=torch.float32 # Use float32 for CPU
# ).to(device)
# caption_model_processor = {'model': caption_model, 'processor': caption_processor}


# --- Image Captioning ---
def get_parsed_content_icon(filtered_boxes, starting_idx, image_source, caption_model_processor, prompt=None, batch_size=16):
    to_pil = ToPILImage()
    if starting_idx:
        non_ocr_boxes = filtered_boxes[starting_idx:]
    else:
        non_ocr_boxes = filtered_boxes
    croped_pil_image = []
    for coord in non_ocr_boxes:
        try:
            xmin, xmax = int(coord[0]*image_source.shape[1]), int(coord[2]*image_source.shape[1])
            ymin, ymax = int(coord[1]*image_source.shape[0]), int(coord[3]*image_source.shape[0])
            cropped_image = image_source[ymin:ymax, xmin:xmax, :]
            cropped_image = cv2.resize(cropped_image, (64, 64))
            croped_pil_image.append(to_pil(cropped_image))
        except:
            continue

    model, processor = caption_model_processor['model'], caption_model_processor['processor']
    if not prompt:
        prompt = "<CAPTION>" if 'florence' in model.config.name_or_path.lower() else "The image shows"

    generated_texts = []
    for i in range(0, len(croped_pil_image), batch_size):
        batch = croped_pil_image[i:i+batch_size]
        if model.device.type == 'cuda':
            inputs = processor(images=batch, text=[prompt]*len(batch), return_tensors="pt", do_resize=False).to(device=device)
        else:
            inputs = processor(images=batch, text=[prompt]*len(batch), return_tensors="pt").to(device=device)
        generated_ids = model.generate(input_ids=inputs["input_ids"], pixel_values=inputs["pixel_values"], max_new_tokens=20, num_beams=1, do_sample=False)
        generated_text = processor.batch_decode(generated_ids, skip_special_tokens=True)
        generated_texts.extend([gen.strip() for gen in generated_text])
    return generated_texts


# --- Helper Functions ---
def detect_text(image_np):
    results = ocr_reader.readtext(image_np)
    return [(r[1], r[0]) for r in results]

def detect_icons(image_pil):
    results = yolo_model.predict(image_pil, conf=0.25)[0]
    return results.boxes.xyxy.tolist()

def draw_boxes_and_export(image_np, elements):
    for el in elements:
        x, y, w, h = el['bbox']
        x2, y2 = x + w, y + h
        color = (0, 255, 0) if el['type'] == 'text' else (255, 0, 0)
        label = el['content'][:20] + "..." if (el['content'] is not None) and (len(el['content']) > 20) else el['content']
        cv2.rectangle(image_np, (x, y), (x2, y2), color, 2)
        cv2.putText(image_np, label, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    return image_np

# def draw_boxes_and_export(image_np, elements):
#     for el in elements:
#         x, y, w, h = el['bbox']
#         x2, y2 = x + w, y + h
#         color = (0, 255, 0) if el['type'] == 'text' else (255, 0, 0)
        
#         # Combine element number and content into label
#         number = el.get('number', '?')
#         content = el.get('content', '')
#         short_content = (content[:20] + "...") if content and len(content) > 20 else content
#         label = f"[{number}] {short_content}" if short_content else f"[{number}]"

#         # Draw box and label
#         cv2.rectangle(image_np, (x, y), (x2, y2), color, 2)
#         cv2.putText(image_np, label, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
#     return image_np

def remove_overlap_new(boxes, iou_threshold, ocr_bbox=None):
    def box_area(box): return (box[2] - box[0]) * (box[3] - box[1])
    def intersection_area(b1, b2):
        x1 = max(b1[0], b2[0])
        y1 = max(b1[1], b2[1])
        x2 = min(b1[2], b2[2])
        y2 = min(b1[3], b2[3])
        return max(0, x2 - x1) * max(0, y2 - y1)
    def IoU(b1, b2):
        inter = intersection_area(b1, b2)
        return max(inter / (box_area(b1) + box_area(b2) - inter + 1e-6), inter / box_area(b1), inter / box_area(b2))
    def is_inside(inner, outer):
        return intersection_area(inner, outer) / box_area(inner) > 0.8

    filtered = []
    if ocr_bbox: filtered.extend(ocr_bbox)
    for i, b1_elem in enumerate(boxes):
        b1 = b1_elem['bbox']
        valid = True
        for j, b2_elem in enumerate(boxes):
            b2 = b2_elem['bbox']
            if i != j and IoU(b1, b2) > iou_threshold and box_area(b1) > box_area(b2):
                valid = False
                break
        if valid:
            if ocr_bbox:
                added = False
                label = ''
                for ocr in ocr_bbox:
                    b3 = ocr['bbox']
                    if is_inside(b3, b1):
                        label += ocr['content'] + ' '
                        try: filtered.remove(ocr)
                        except: continue
                    elif is_inside(b1, b3):
                        added = True
                        break
                if not added:
                    filtered.append({'type': 'icon', 'bbox': b1, 'interactivity': True, 'content': label.strip() or None})
            else:
                filtered.append(b1_elem)
    return filtered


# --- Main Pipeline ---
def process_image_final(image_path):
    image_pil = Image.open(image_path).convert("RGB")
    image_np = np.array(image_pil)
    h, w = image_np.shape[:2]

    # Step 1: OCR
    text_boxes = detect_text(image_np)

    # Step 2: Icon Detection
    icon_boxes = detect_icons(image_pil)

    # Step 3: Convert to normalized boxes
    icon_elements = [{'type': 'icon', 'bbox': [x1/w, y1/h, x2/w, y2/h], 'interactivity': True, 'content': None}
                     for x1, y1, x2, y2 in icon_boxes]
    ocr_elements = [{'type': 'text', 'bbox': [poly[0][0]/w, poly[0][1]/h, poly[2][0]/w, poly[2][1]/h], 'interactivity': False, 'content': txt}
                    for txt, poly in text_boxes]

    # Step 4.5: Filter overlaps
    filtered = remove_overlap_new(icon_elements, iou_threshold=0.7, ocr_bbox=ocr_elements)
    filtered = sorted(filtered, key=lambda x: x['content'] is None)
    start_idx = next((i for i, f in enumerate(filtered) if f['content'] is None), len(filtered))

    # # Step 5: Caption icons without text
    filtered_tensor = torch.tensor([f['bbox'] for f in filtered])
    icon_captions = get_parsed_content_icon(filtered_tensor, start_idx, image_np, caption_model_processor, batch_size=16)
    for i in range(start_idx, len(filtered)):
        filtered[i]['content'] = icon_captions[i - start_idx]

    # Step 6: Convert to pixel-space format
    elements = []
    i=0
    for el in filtered:
        x1, y1, x2, y2 = [int(val * dim) for val, dim in zip(el['bbox'], [w, h, w, h])]
        elements.append({
            'number': i,
            'type': el['type'],
            'bbox': [x1, y1, x2 - x1, y2 - y1],
            'content': el['content']
        })
        i+=1

    # Step 7: Draw & Save
    final_img = draw_boxes_and_export(image_np.copy(), elements)
    Image.fromarray(final_img).save("output_final_2.png")
    with open("output_final_2.json", "w") as f:
        json.dump(elements, f, indent=2)

    print("✅ Saved: output_final_2.png")
    print("📄 Saved: output_final_2.json")
    return elements

# Paths
img_cache_path = "cache/img_cache_path.json"
screenshot_cached_path = "cache/screenshot_cache_path.json"
screenshot_cache_path = "cache/image_bbox_cache.pkl"
element_cache_path = "cache/path_element_cache.pkl"
embedding_cache_path = "cache/embedding_cache.pkl"
path_key_map_path = "cache/path_key_map.pkl"
os.makedirs("cache", exist_ok=True)

# Load caches
load_pickle = lambda path: pickle.load(open(path, "rb")) if os.path.exists(path) else {}
screenshot_cache = load_pickle(screenshot_cache_path)
element_cache = load_pickle(element_cache_path)
embedding_cache = load_pickle(embedding_cache_path)
path_key_map = load_pickle(path_key_map_path)

# Utility
hash_image = lambda img: hashlib.md5(img.tobytes()).hexdigest()
model = SentenceTransformer("all-MiniLM-L6-v2")

def get_embedding(text):
    if text in embedding_cache:
        return embedding_cache[text]
    emb = model.encode(text, convert_to_tensor=True)
    embedding_cache[text] = emb
    if len(embedding_cache) > 1000:
        embedding_cache.pop(next(iter(embedding_cache)))
    return emb

def match_coords(bboxes1, bboxes2):
    return sorted(bboxes1) == sorted(bboxes2)

def crop_quadrant(image, quadrant, margin_ratio=0.1):
    h, w = image.shape[:2]
    margin_y, margin_x = int(h * margin_ratio), int(w * margin_ratio)
    mid_x, mid_y = w // 2, h // 2

    qmap = {
        "Top-Left": (0, 0, mid_y + margin_y, mid_x + margin_x),
        "Top-Right": (0, mid_x - margin_x, mid_y + margin_y, w),
        "Bottom-Left": (mid_y - margin_y, 0, h, mid_x + margin_x),
        "Bottom-Right": (mid_y - margin_y, mid_x - margin_x, h, w),
        "Top-Center": (0, mid_x - margin_x, mid_y + margin_y, mid_x + margin_x),
        "Bottom-Center": (mid_y - margin_y, mid_x - margin_x, h, mid_x + margin_x),
        "Top": (0, 0, mid_y + margin_y, w),
        "Bottom": (mid_y - margin_y, 0, h, w),
        "Center": (mid_y - margin_y, mid_x - margin_x, mid_y + margin_y, mid_x + margin_x),
        "Left": (0, 0, h, mid_x + margin_x),
        "Right": (0, mid_x - margin_x, h, w)
    }

    if quadrant in qmap:
        y1, x1, y2, x2 = qmap[quadrant]
        return image[y1:y2, x1:x2], (y1, x1)
    else:
        return image, (0, 0)


def similarity_score(instruction_emb, cached_instruction_emb):
    if (instruction_emb is None) or (cached_instruction_emb is None):
        return 0
    return float(util.pytorch_cos_sim(instruction_emb, cached_instruction_emb)[0])

def retrieve_from_img_hash(img_hash, cache_path, instruction):
    if os.path.isfile(cache_path):
        with open(cache_path, 'r') as f:
            cached_data = json.load(f)
    else:
        return None

    if cached_data.get(img_hash) is not None:
        info_cached_all = cached_data.get(img_hash)
        instruction_emb = get_embedding(instruction)
        for info_cached in info_cached_all:
            cached_instruction = info_cached.get('instruction')
            cached_instruction_emb = get_embedding(cached_instruction)
            print(instruction, cached_instruction)
            sim = similarity_score(instruction_emb, cached_instruction_emb)
            if sim > 0.8:
                return {'source': 'image_hash_cache', 'all_elements': info_cached.get('all_elements', []), 'matches': info_cached.get('matches'),
                        'best_match': info_cached.get('best_match'), 'bbox_click': info_cached.get('bbox_click')}

    return None

def retrieve_from_merchant_cache(merchant, cache_path, elements, instruction):
    if os.path.isfile(cache_path):
        with open(cache_path, 'r') as f:
            cached_data = json.load(f)
    else:
        cached_data = {}

    if cached_data.get(merchant) is None:
        return None

    instruction_emb = get_embedding(instruction)
    bboxes = [tuple(el['bbox']) for el in elements]


    cached_data_merchant = cached_data.get(merchant)
    for cached_instruction, cached_bboxes_all in cached_data_merchant.items():
        for cached_bboxes in cached_bboxes_all:
            cached_omniparser_bbox = [tuple(el['bbox']) for el in cached_bboxes.get('all_elements', [])]
            if match_coords(bboxes, cached_omniparser_bbox):
                cached_instruction_emb = get_embedding(cached_instruction)
                sim = similarity_score(instruction_emb, cached_instruction_emb)
                if sim > 0.8:
                    return {'source': 'merchant_cache', 'all_elements': cached_bboxes.get('all_elements', []), 'matches': cached_bboxes.get('matches'),
                            'best_match': cached_bboxes.get('best_match'), 'bbox_click': cached_bboxes.get('bbox_click')}
#                 else:
#                     return {'source': 'check_similarity_merch_cache', 'cached_data': cached_bboxes}

    cached_instruction_list = list(cached_data_merchant.keys())

    for inst in cached_instruction_list:
        cached_instruction_emb = get_embedding(inst)
        sim = similarity_score(instruction_emb, cached_instruction_emb)
        if sim > 0.8:
            cached_bboxes_all = cached_data_merchant.get(inst)
            for el in elements:
                for cached_bboxes in cached_bboxes_all:
                    print(cached_bboxes.keys())
                    print(cached_bboxes.get('bbox_click'))
                    print(el['bbox'])
                    if (tuple(cached_bboxes.get('bbox_click')) == tuple(el['bbox'])) and (similarity_score(get_embedding(el.get('content')), instruction_emb ) > 0.6):
                        return {'source': 'element_match_cache', 'all_elements': cached_bboxes.get('all_elements', []), 'matches': cached_bboxes.get('matches'),
                                'best_match': cached_bboxes.get('best_match'), 'bbox_click': cached_bboxes.get('bbox_click')}

    return None

def write_to_merchant_cache(merchant, cache_path, bboxes, instruction):
    if os.path.isfile(cache_path):
        with open(cache_path, 'r') as f:
            cached_data = json.load(f)
    else:
        cached_data = {}

    if cached_data.get(merchant) is None:
        cached_data[merchant] = {}

    if cached_data[merchant].get(instruction) is None:
        cached_data[merchant][instruction] = []

    cached_data[merchant][instruction].append(bboxes)

    with open(cache_path, 'w') as f:
        json.dump(cached_data, f)

def write_to_img_cache(img_hash, cache_path, bboxes, instruction):
    if os.path.isfile(cache_path):
        with open(cache_path, 'r') as f:
            cached_data = json.load(f)
    else:
        cached_data = {}

    if not cached_data.get(img_hash):
        cached_data[img_hash] = []

    cached_data[img_hash].append({**{'instruction': instruction}, **bboxes})

    with open(cache_path, 'w') as f:
        json.dump(cached_data, f)

def detect_element_in_screenshot_updated(image_path, merchant, instruction="Click on Sign In button", save_path='out', path=None, action_check=None, width=None, height=None, screen_size_x=None, screen_size_y=None, holo_fallback=False):
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img_hash = hash_image(gray)

    elements, filtered, image_np = process_image_omniparser(image_path, save_path)
    bboxes = [tuple(el['bbox']) for el in elements]

    # Step 1: Check from image cache
    cached_elements = retrieve_from_img_hash(img_hash, img_cache_path, instruction)

    if not cached_elements:
        cached_elements = retrieve_from_merchant_cache(merchant, screenshot_cached_path, elements, instruction)

    if cached_elements is not None:
        return cached_elements, img_hash

    dx, dy = 0, 0
    w, h = image_np.shape[:2]
    target_range = [dx, dy, dx + w, dy + h]
    matches = []
    results = {}

    if holo_fallback or ((action_check is not None) and (action_check['action']== 'type')):
        results = {'source': 'holo_model', 'all_elements': elements}
        bbox = ask_holo(f"""Detect {action_check['target']}: {action_check['target_description']} in the image.""", image_path)
        try:
            if bbox:
                for index in range(4):
                    if index in [0,2]:
                        bbox[index] =  bbox[index] / screen_size_x * width
                    else:
                        bbox[index] =  bbox[index] / screen_size_y * height
                label = action_check['target']
                print(bbox)
                el = {'bbox': [bbox[0], bbox[1], bbox[2]-bbox[0], bbox[3]-bbox[1]], 'content': label, 'type': 'icon',
                       'similarity_match': 1}
                matches.append(el)
            results['matches'] = matches
        except:
            print('unable')
    else:
        results = {'source': 'florence', 'all_elements': elements}
        florence_elements = florence_run(filtered, target_range, image_np)
        instruction_emb = get_embedding(instruction)

        for el in florence_elements:
            if el.get('content'):
                sim = float(util.pytorch_cos_sim(instruction_emb, get_embedding(el['content']))[0])
                el['similarity_match'] = sim
                if sim > 0.6:
                    matches.append(el)
        results['matches'] = matches

    if not matches:
        results = {'source': 'holo_model', 'all_elements': elements}
        bbox = ask_holo(f"""Detect {action_check['target']}: {action_check['target_description']} in the image.""", image_path)
        try:
            if bbox:
                for index in range(4):
                    if index in [0,2]:
                        bbox[index] =  bbox[index] / screen_size_x * width
                    else:
                        bbox[index] =  bbox[index] / screen_size_y * height
                label = action_check['target']
                print(bbox)
                el = {'bbox': [bbox[0], bbox[1], bbox[2]-bbox[0], bbox[3]-bbox[1]], 'content': label, 'type': 'icon',
                       'similarity_match': 1}
                matches.append(el)
            results['matches'] = matches
        except:
            print('unable')

    if matches:
        best_match = max(matches, key=lambda x: x.get('similarity_match', 0))
        matches = best_match
        results['best_match'] = [best_match]
        bbox = best_match['bbox']
        results['bbox_click'] = bbox

        return results, img_hash

    return None, img_hash

def r_mcts_search(root_state, memory, n_simulations=100, early_stop=True):
    root = Node(root_state)
    success_path = None

    for _ in range(n_simulations):
        node = root

        # Selection
        while not node.is_terminal() and node.is_fully_expanded():
            node = node.best_child()

        # Expansion
        if not node.is_terminal():
            node = node.expand()

        # Value + rollout + reflection
        debate_value = multi_agent_value_estimation(node.state)
        rollout_value = rollout(node.state)
        reward = (debate_value + rollout_value) / 2
        node.backpropagate(reward)

        # Reflect if mismatch
        if abs(debate_value - rollout_value) > 0.2:
            reflection = reflect_on_action(node.state, node.action_taken, debate_value, rollout_value)
            memory.store(node.state.encode(), node.state.step_id, reflection)

        # ✅ BREAK on success
        if rollout_value >= 0.9:
            success_path = get_successful_path(node)
            break

    return success_path or get_successful_path(root.best_child(c=0))

def multi_agent_value_estimation(state, pre_img, post_img):
    agents = [agent_optimistic, agent_skeptical, agent_neutral]

    evaluations = []
    for agent in agents:
        response = agent(state, pre_img, post_img)
        evaluations.append(response)

    return judge_model(evaluations, pre_img, post_img)

def agent_optimistic(state, pre_img, post_img):
    prompt = f"""You are an optimistic expert web agent.
Goal: {state}

You are given two screenshots:
1. BEFORE an action was taken.
2. AFTER the action was taken.

Based on the change between these two states, How promising the transition is toward completing the goal?

Respond only in JSON format:

{{
  "score": float between 0.0 and 1.0,
  "reason": brief justification on how promising is the state
}}
"""
    resp = json.loads(ask_gemini(prompt, [pre_img, post_img]).strip())
    print('optimistic')
    print(resp)
    return resp

def agent_skeptical(state, pre_img, post_img):
    prompt = f"""You are a skeptical expert web agent.
Goal: {state}

You are given two screenshots:
1. BEFORE an action was taken.
2. AFTER the action was taken.

Based on the change between these two states, What are the risks or flaws in achieving the goal?

Respond only in JSON format:

{{
  "score": float between 0.0 and 1.0,
  "reason": brief justification on the risks or flaws involved
}}
"""
    resp = json.loads(ask_gemini(prompt, [pre_img, post_img]).strip())
    print('skeptical')
    print(resp)
    return resp

def agent_neutral(state, pre_img, post_img):
    prompt = f"""You are a neutral and unbiased expert web agent.
Goal: {state}

You are given two screenshots:
1. BEFORE an action was taken.
2. AFTER the action was taken.

Based on the change between these two states, How likely is it that this state leads to goal success?

Respond only in JSON format:

{{
  "score": float between 0.0 and 1.0,
  "reason": brief justification
}}
"""
    resp = json.loads(ask_gemini(prompt, [pre_img, post_img]).strip())
    print('neutral')
    print(resp)
    return resp

def judge_model(evaluations, pre_img, post_img):
    reasons = "\n".join([f"Score: {e['score']}, Reason: {e['reason']}" for e in evaluations])
    prompt = f"""
You are a fair and wise judge.

Given these evaluations, provide a final score from 0 to 1 and explain your reasoning. In case of captcha verification, check if it is bypassed, if yes then score should be 1

{reasons}

Respond only in JSON format:

{{
  "score": float between 0.0 and 1.0,
  "reason": brief justification
}}
"""
    resp = json.loads(ask_gemini(prompt).strip())
    print('judge model')
    print(resp)
    return resp

def rollout(state):
    current = state
    steps = 0
    while not current.is_done() and steps < 10:
        action = random.choice(current.get_possible_actions())
        current = current.perform_action(action)
        steps += 1
    return current.evaluate_success()

def get_successful_path(node):
    path = []
    while node.parent:
        path.append((node.action_taken, node.state.encode(), node.state.step_id))
        node = node.parent
    path.reverse()
    return path  # You can now store this in your KB

def detect_element_in_screenshot(image_path, instruction="Click on Sign In button", save_path='out', path=None):
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img_hash = hash_image(gray)

    elements, filtered, image_np = process_image_omniparser(image_path, save_path)
    bboxes = [tuple(el['bbox']) for el in elements]

    # Step 1: Check screenshot cache (bounding box match)
    for cached_hash, cached_data in screenshot_cache.items():
        cached_bboxes = [tuple(el['bbox']) for el in cached_data.get('all_elements', [])]
        if match_coords(bboxes, cached_bboxes):
            print("✅ Exact bounding box match found in screenshot cache")
            instruction_emb = get_embedding(instruction)
            matches = []
            for el in cached_data.get('best_match'):
                if el.get('content'):
                    sim = float(util.pytorch_cos_sim(instruction_emb, get_embedding(el['content']))[0])
                    el['similarity_match'] = sim
                    if sim > 0.6:
                        matches.append(el)
            return {"source": "bbox_cache", "matches": matches, "all_elements": cached_data.get('all_elements')}, img_hash

    # Step 2: Element cache lookup by path and bbox
    matches = []
    if path is not None:
        path_key = json.dumps(path, sort_keys=True)
        if path_key in element_cache:
            for el in elements:
                for cached_el in element_cache[path_key]:
                    if tuple(cached_el['bbox']) == tuple(el['bbox']):
                        print("🔍 Element matched by bbox with exact path")
                        cached_el['similarity_match'] = 1
                        matches.append(cached_el)

        if matches:
            print("⚠️ Screenshot not matched, but path-element cache hit")
            return {
                "source": "path_cache",
                "matches": matches,
                "all_elements": elements
            }, img_hash

    # Step 3: Florence fallback (semantic fallback)
    quadrant = None
    if quadrant:
        cropped_img, (dy, dx) = crop_quadrant(img, quadrant)
    else:
        cropped_img = img
        dy, dx = 0, 0

    cropped_path = "temp_florence.png"
    cv2.imwrite(cropped_path, cropped_img)
    w, h = image_np.shape[:2]
    target_range = [dx, dy, dx + w, dy + h]
    florence_elements = florence_run(filtered, target_range, image_np)

    for el in florence_elements:
        x, y, w, h = el['bbox']
        el['bbox'] = [x + dx, y + dy, w, h]

    instruction_emb = get_embedding(instruction)
    final_matches = []
    for el in florence_elements:
        if el.get('content'):
            sim = float(util.pytorch_cos_sim(instruction_emb, get_embedding(el['content']))[0])
            el['similarity_match'] = sim
            if sim > 0.6:
                final_matches.append(el)

    # Update screenshot cache
#     screenshot_cache[img_hash] = florence_elements

    # Update element cache
    if path is not None:
        path_key = json.dumps(path, sort_keys=True)

        # Save raw path for human-readable inspection
        if path_key not in path_key_map:
            path_key_map[path_key] = path

    # Save all caches
#     with open(screenshot_cache_path, "wb") as f: pickle.dump(screenshot_cache, f)
#     with open(element_cache_path, "wb") as f: pickle.dump(element_cache, f)
    with open(embedding_cache_path, "wb") as f: pickle.dump(embedding_cache, f)
    with open(path_key_map_path, "wb") as f: pickle.dump(path_key_map, f)

    return {"source": "florence", "matches": final_matches, "all_elements": florence_elements}, img_hash

# Optional Debug Utility
def print_cached_paths():
    for key, raw_path in path_key_map.items():
        print(f"\n🔑 Key: {key}")
        print("📜 Raw Path:")
        for step in raw_path:
            print(f"  - {step}")

def florence_run(filtered, target_range, image_np):
    start_idx = next((i for i, f in enumerate(filtered) if f['content'] is None), len(filtered))
    [x1, y1, x2, y2] = target_range
    h, w = image_np.shape[:2]
    
    # normalized_target_range = [x1 / w, y1 / h, x2 / w, y2 / h]

    # # Step 5: Caption icons without text
    filtered_tensor = torch.tensor([f['bbox'] for f in filtered])
    icons_in_range = [i for i, f in enumerate(filtered) if f['content'] is None and is_inside_range(f['bbox'], target_range)]
    print("icons_in_range", icons_in_range)

    # Step 6: Convert to pixel-space format
    # Caption only selected icons
    if icons_in_range:
        selected_boxes = torch.tensor([filtered[i]['bbox'] for i in icons_in_range])
        captions = get_parsed_content_icon(selected_boxes, 0, image_np, caption_model_processor, batch_size=16)
        for idx, i in enumerate(icons_in_range):
            filtered[i]['content'] = captions[idx]

    elements = []
    i=0
    for el in filtered:
        x1, y1, x2, y2 = [int(val * dim) for val, dim in zip(el['bbox'], [w, h, w, h])]
        elements.append({
            'number': i,
            'type': el['type'],
            'bbox': [x1, y1, x2 - x1, y2 - y1],
            'content': el['content']
        })
        i+=1

    return elements

# --- Main Pipeline ---
def process_image_omniparser(image_path, path_save):
    image_pil = Image.open(image_path).convert("RGB")
    image_np = np.array(image_pil)
    h, w = image_np.shape[:2]

    # Step 1: OCR
    text_boxes = detect_text(image_np)

    # Step 2: Icon Detection
    icon_boxes = detect_icons(image_pil)

    # Step 3: Convert to normalized boxes
    icon_elements = [{'type': 'icon', 'bbox': [x1/w, y1/h, x2/w, y2/h], 'interactivity': True, 'content': None}
                     for x1, y1, x2, y2 in icon_boxes]
    ocr_elements = [{'type': 'text', 'bbox': [poly[0][0]/w, poly[0][1]/h, poly[2][0]/w, poly[2][1]/h], 'interactivity': False, 'content': txt}
                    for txt, poly in text_boxes]

    # Step 4.5: Filter overlaps
    filtered = remove_overlap_new(icon_elements, iou_threshold=0.7, ocr_bbox=ocr_elements)
    filtered = sorted(filtered, key=lambda x: x['content'] is None)
    start_idx = next((i for i, f in enumerate(filtered) if f['content'] is None), len(filtered))

    # # # Step 5: Caption icons without text
    # filtered_tensor = torch.tensor([f['bbox'] for f in filtered])
    # icon_captions = get_parsed_content_icon(filtered_tensor, start_idx, image_np, caption_model_processor, batch_size=16)
    # for i in range(start_idx, len(filtered)):
    #     filtered[i]['content'] = icon_captions[i - start_idx]

    # Step 6: Convert to pixel-space format
    elements = []
    i=0
    for el in filtered:
        x1, y1, x2, y2 = [int(val * dim) for val, dim in zip(el['bbox'], [w, h, w, h])]
        elements.append({
            'number': i,
            'type': el['type'],
            'bbox': [x1, y1, x2 - x1, y2 - y1],
            'content': el['content']
        })
        i+=1

    # Step 7: Draw & Save
    final_img = draw_boxes_and_export(image_np.copy(), elements)
    Image.fromarray(final_img).save(path_save + ".png")
    with open(path_save + ".json", "w") as f:
        json.dump(elements, f, indent=2)

    print(f"✅ Saved: {path_save}.png")
    print(f"📄 Saved: {path_save}.json")
    return elements, filtered, image_np


def return_options(clean_profile_path):
    options = Options()
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-gpu")
    options.add_argument("--start-fullscreen")
    options.add_argument("--window-position=0,0")
    options.add_argument("--no-remote")
    options.add_argument("--new-window")
    options.add_argument("--hide-bookmarks-bar")
    options.add_argument("--hide-scrollbars")
    options.add_argument("--kiosk")
    options.add_argument("--touch-events=enabled")
    options.add_argument("--enable-touch-drag-drop")
    options.add_argument("--enable-features=TouchEventFeatureDetection")
    options.add_argument("--disable-extensions")
    options.add_argument("--disable-plugins")
    options.add_argument("--disable-images")
    options.add_argument("--disable-javascript")
    options.add_argument("--disable-popup-blocking")
    options.add_argument("--block-new-web-contents")
    options.add_argument("--no-first-run")
    options.add_argument("--disable-features=VizDisplayCompositor")
    options.add_argument("--force-device-scale-factor=1")
    options.add_argument("--enable-features=OverlayScrollbar")
    options.add_argument("--enable-features=TouchSelection")
    options.add_argument("--enable-features=TouchpadAndWheelScrollLatching")
    # Password Manager Disabling
    options.add_argument("--disable-password-manager")
    options.add_argument("--disable-save-password-bubble")
    options.add_argument("--password-store=basic")
    options.add_argument("--disable-features=PasswordManager")
    options.add_argument("--disable-features=PasswordGeneration")
    options.add_argument("--disable-features=AutofillPasswordGeneration")
    options.add_argument("--disable-password-generation")
    options.add_argument("--disable-save-password-bubble")
    options.add_argument("--disable-features=PasswordImport")
    options.add_argument("--disable-features=PasswordExport")
    options.add_argument("--disable-autofill")
    options.add_argument("--disable-autofill-keyboard-accessory-view")
    options.add_argument("--disable-features=AutofillEnableAccountWalletStorage")
    options.add_argument("--disable-features=AutofillServerCommunication")
    options.add_argument("--disable-features=AutofillUploadThrottling")
    options.add_argument("--disable-single-click-autofill")
    options.add_argument("--disable-features=FormControlsRefresh")
    options.add_argument("--disable-features=WebPayments")
    options.add_argument("--disable-features=PaymentRequest")

    # Notifications and Prompts Disabling
    options.add_argument("--disable-notifications")
    options.add_argument("--disable-desktop-notifications")
    options.add_argument("--disable-web-notifications")
    options.add_argument("--disable-push-messaging")
    options.add_argument("--disable-features=NotificationTriggers")
    options.add_argument("--disable-features=Notifications")
    options.add_argument("--disable-features=PermissionsPolicyHeader")
    options.add_argument("--disable-features=PermissionsPrompts")
    options.add_argument("--disable-permission-action-reporting")

    # Location and Media Prompts
    options.add_argument("--disable-geolocation")
    options.add_argument("--disable-features=MediaDevicesNotificationPrompt")
    options.add_argument("--disable-features=GetUserMediaScreenCapturing")
    options.add_argument("--use-fake-ui-for-media-stream")
    options.add_argument("--use-fake-device-for-media-stream")
    options.add_argument("--disable-user-media-security")

    # Download and File Prompts
    options.add_argument("--disable-features=DownloadBubble")
    options.add_argument("--disable-features=DownloadBubbleV2")
    options.add_argument("--disable-download-notification")
    options.add_argument("--disable-features=SafeBrowsingEnhanced")
    options.add_argument("--disable-features=SafeBrowsing")
    options.add_argument("--disable-client-side-phishing-detection")

    # Cookie and Privacy Prompts
    options.add_argument("--disable-features=CookiesWithoutSameSiteMustBeSecure")
    options.add_argument("--disable-features=SameSiteByDefaultCookies")
    options.add_argument("--disable-features=CookieDeprecationMessages")
    options.add_argument("--disable-features=PrivacySandboxSettings4")
    options.add_argument("--disable-features=PrivacySandboxAdsAPIsOverride")

    # Update and Sync Prompts
    options.add_argument("--disable-background-timer-throttling")
    options.add_argument("--disable-backgrounding-occluded-windows")
    options.add_argument("--disable-features=AutofillShowTypePredictions")
    options.add_argument("--disable-sync")
    options.add_argument("--disable-background-sync")
    options.add_argument("--disable-features=BackgroundSync")

    # Install and App Prompts
    options.add_argument("--disable-features=WebAppInstallation")
    options.add_argument("--disable-features=DesktopPWAsWithoutExtensions")
    options.add_argument("--disable-features=InstallableAmbientBadgeInfoBar")
    options.add_argument("--disable-features=AppBanners")
    options.add_argument("--disable-add-to-shelf")

    # Security and Certificate Prompts
    options.add_argument("--ignore-certificate-errors")
    options.add_argument("--ignore-ssl-errors")
    options.add_argument("--ignore-certificate-errors-spki-list")
    options.add_argument("--ignore-certificate-errors-spki-list-and-mixed-content")
    options.add_argument("--allow-running-insecure-content")
    options.add_argument("--disable-features=InsecureDownloadWarnings")

    # Translation and Language Prompts
    options.add_argument("--disable-features=Translate")
    options.add_argument("--disable-translate")

    # Misc Prompts and Features
    options.add_argument("--disable-features=GlobalMediaControls")
    options.add_argument("--disable-features=MediaSessionService")
    options.add_argument("--disable-features=HardwareMediaKeyHandling")
    options.add_argument("--disable-features=MediaRouter")
    options.add_argument("--disable-features=DialMediaRouteProvider")
    options.add_argument("--disable-features=CastMediaRouteProvider")
    options.add_argument("--disable-hang-monitor")
    options.add_argument("--disable-prompt-on-repost")
    options.add_argument("--disable-default-apps")
    options.add_argument("--no-default-browser-check")
    options.add_argument("--disable-features=ChromeWhatsNewUI")
    options.add_argument("--disable-features=ProactiveTabFreezeAndDiscard")
    options.add_argument("--incognito")
    options.add_argument("--window-size=1920,1080")
    options.add_argument(f"--user-data-dir={clean_profile_path}")
    options.add_argument("--proxy-server=localhost:8080")
    options.add_argument("--remote-debugging-port=9222")

    return options


class ScreenshotConfig:
    def __init__(self, base_dir="/tmp/mind2web_train"):
        self.base_dir = base_dir
        self.website = ""
        self.task = ""

    @property
    def current_dir(self):
        safe_website = self.website.replace("/", "_")
        safe_task = self.task.replace("/", "_")
        return os.path.join(self.base_dir, safe_website, safe_task)

screenshot_config = ScreenshotConfig()
