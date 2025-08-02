import subprocess
import time
import re
import configparser
import shutil
import subprocess
import os
import sys
from pyvirtualdisplay import Display
import signal
import numpy as np
import io
import json
import pathlib
from PIL import Image, ImageDraw, ImageFont
from utils import *
from planning_module import *
import torch, glob
from concurrent.futures import ThreadPoolExecutor, as_completed
from holo_model import *
import pychrome
from PIL import ImageChops
from skimage.metrics import structural_similarity as ssim
import tempfile
import pandas as pd


os.environ["DISPLAY"] = f":99"

global scroll_attempts
scroll_attempts = 0

def launch_mitmproxy_background():
    return subprocess.Popen([
        "mitmdump", "-s", "mitmproxy_monitor.py"
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def cleanup_existing_processes():
    print("🧹 Cleaning up any old Firefox, Xvfb, x11vnc processes...")
    processes = ["Xvfb", "firefox"]#, "x11vnc"]

    for proc in processes:
        try:
            subprocess.run(["pkill", "-f", proc], check=False)
            print(f"✅ Killed old process: {proc}")
        except Exception as e:
            print(f"⚠️ Could not kill {proc}: {e}")

    time.sleep(2)  # Give time for system to cleanup

# ========== Setup ==========

cleanup_existing_processes()
# Temporary path for Chromium user data (gets wiped every time)
clean_profile_path = "/tmp/chrome-kiosk-clean-session"

subprocess.Popen(['Xvfb', ':99', '-screen', '0', '1920x1080x24', '-ac', '+extension', 'GLX', '+render', '-noreset'])
os.environ['DISPLAY'] = ':99'
print(f"✅ Manual Xvfb started on DISPLAY={os.environ['DISPLAY']}")

import pyautogui
pyautogui.FAILSAFE = False
os.environ['DISPLAY'] = ':99'

import shutil
import os
import stat
import time

def force_delete_dir(path, retries=5, delay=1):
    def onerror(func, path, exc_info):
        # Change permissions and try again
        try:
            os.chmod(path, stat.S_IWRITE)
            func(path)
        except Exception as e:
            print(f"⚠️ Still failed to delete {path}: {e}")

    for attempt in range(1, retries + 1):
        try:
            shutil.rmtree(path, onerror=onerror)
            print(f"✅ Successfully deleted {path}")
            return
        except Exception as e:
            print(f"❌ Attempt {attempt} failed: {e}")
            time.sleep(delay)
            delay *= 2  # Exponential backoff

    print(f"⚠️ Failed to fully delete {path} after {retries} attempts. Continuing anyway.")

def start_process():
    # Always remove the previous session
    if os.path.exists(clean_profile_path):
        force_delete_dir(clean_profile_path)
#         shutil.rmtree(clean_profile_path)

    # Optional: recreate directory (Chromium will do this too)
    os.makedirs(clean_profile_path, exist_ok=True)

    # Start x11vnc
    subprocess.Popen(['x11vnc', '-display', os.environ['DISPLAY'], '-nopw', '-listen', 'localhost', '-xkb'])
    import pyautogui
    pyautogui.FAILSAFE = False

    temp_profile = tempfile.mkdtemp()

    # --- START OF CHANGE 4 (Initial Launch) ---
    # Kill all previous Chromium processes before the initial launch
    print("Attempting to kill previous Chromium processes before initial launch...")
    try:
        subprocess.run("pkill -f '/usr/bin/chromium'", shell=True, check=True)
        subprocess.run("pkill -f '/snap/bin/chromium'", shell=True, check=True)
        print("Previous Chromium processes killed successfully.")
        time.sleep(2) # Give a small delay for cleanup
    except subprocess.CalledProcessError as e:
        print(f"No previous Chromium processes found or error during kill: {e}")
    except Exception as e:
        print(f"An unexpected error occurred while killing Chromium: {e}")
    # --- END OF CHANGE 4 ---

# ====== UTILS ======

# Screenshot saving function
def save_screenshot(step_name):
    path = os.path.join(screenshot_config.current_dir, f"{step_name}.png")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pyautogui.screenshot(path)

    print(f"[📸] Screenshot saved: {path}")
    return path, pyautogui.size().width, pyautogui.size().height

def images_similar(img1, img2, threshold=0.98):
    img1 = img1.convert("L")
    img2 = img2.convert("L")
    arr1 = np.array(img1)
    arr2 = np.array(img2)

    if arr1.shape != arr2.shape:
        return False

    score, _ = ssim(arr1, arr2, full=True)
    return score >= threshold

# ====== CAPTCHA SOLVING ======
def handle_checkbox_captcha(img, screen_size_x, screen_size_y):
    prompt = """Detect if the image contains a CAPTCHA checkbox (for example “I’m not a robot”)."""
    coords = ask_holo(prompt, img)
    try:
        if coords:
            for index in range(4):
                if index in [0,2]:
                    coords[index] =  coords[index] / screen_size_x * pyautogui.size().width
                else:
                    coords[index] =  coords[index] / screen_size_y * pyautogui.size().height
            x = (coords[0] + coords[2]) / 2
            y = (coords[1] + coords[3]) / 2
            pyautogui.moveTo(x, y, duration=1)
            pyautogui.click()
            wait_for_page_load()
            time.sleep(10)
            print("✅ Clicked CAPTCHA checkbox.")
            return True
    except Exception as e:
        print(f"⚠️ Could not parse checkbox CAPTCHA response: {e}")
    return False

def solve_text_captcha(img):
    solve_prompt = """
You are given a screenshot containing a text CAPTCHA.
Identify the CAPTCHA text and return the string value only.
If you cannot confidently identify the text, return null.
Do not explain. Only return the string.
"""
    response = ask_gemini(solve_prompt, img).strip()
    if response and response.lower() != "null":
        print(f"✅ Gemini Solved CAPTCHA: {response}")
        pyautogui.typewrite(response, interval=0.1)
        pyautogui.press('enter')
        wait_for_page_load()
        return True
    print("⚠️ Could not solve text CAPTCHA with Gemini.")
    return False

def handle_press_and_hold_captcha(img):
    prompt = """Detect if the image contains a PRESS and HOLD button. The box_2d should be [ymin, xmin, ymax, xmax]
Output Format - JSON
{{
    'label': <Type of element with description>,
    'box_2d': <Coordinates>
}}
"""
    response = ask_gemini(prompt, img).strip()
    try:
        coords = json.loads(response)
        if coords:
            if type(coords)==dict:
                coords = coords.get('box_2d')
            elif type(coords[0])==dict:
                coords = coords[0].get('box_2d')
            x = pyautogui.size().width * (coords[1] + coords[3]) / 2000
            y = pyautogui.size().height * (coords[0] + coords[2]) / 2000
            pyautogui.moveTo(x, y, duration=1)
            pyautogui.mouseDown()

            # Hold for 10 seconds
            time.sleep(10)

            # Release the mouse button
            pyautogui.mouseUp()
            # pyautogui.click()
            time.sleep(5)
            print("✅ Clicked CAPTCHA checkbox.")
    except Exception as e:
        print(f"⚠️ Could not parse checkbox CAPTCHA response: {e}")
    # Press and hold the left mouse button

def handle_identifying_objects(img_path):
    prompt = """Detect all squares having required objects for the CAPTCHA solving from the screenshot. The box_2d should be [ymin, xmin, ymax, xmax]

For example, if screenshot requires detecting traffic lights, return coordinates of all possible squares of traffic lights in the CAPTCHA section of screenshot.

Only those squares which contain required objects/part of objects must be returned.

Output Format - JSON
[
    {{
        'label': <Object name with description>,
        'box_2d': <Coordinates>
    }},
    ...
]
"""
    response = ask_gemini(prompt, img).strip()
    try:
        coords_lst = json.loads(response)
        if coords_lst:
            for coords in coords_lst:
                if type(coords)==dict:
                    coords = coords.get('box_2d')
                elif type(coords[0])==dict:
                    coords = coords[0].get('box_2d')
                x = pyautogui.size().width * (coords[1] + coords[3]) / 2000
                y = pyautogui.size().height * (coords[0] + coords[2]) / 2000
                pyautogui.moveTo(x, y, duration=1)
                pyautogui.click()
                print("✅ Clicked CAPTCHA.")
    except Exception as e:
        print(f"⚠️ Could not parse CAPTCHA response: {e}")

def detect_and_solve_captcha(img_path, screen_size_x, screen_size_y):
    img_path, _,_ = save_screenshot('detect_captcha')
    detect_prompt = """Does this screen contain a CAPTCHA like checkbox (verify I am human), identifying objects like traffic lights to verify as human, pressing and holding etc? Respond with 'text', 'checkbox', 'press_and_hold', 'recaptcha', 'identifying_objects' or 'none'."""
    response = ask_gemini(detect_prompt, image_path=img_path).lower().strip()
    if "checkbox" in response:
        print("🧩 CAPTCHA checkbox detected.")
        handle_checkbox_captcha(img_path, screen_size_x, screen_size_y)

    elif "text" in response:
        print("🧩 Text CAPTCHA detected. Attempting to solve.")
        if not solve_text_captcha(img_path):
            input("Please solve the CAPTCHA manually, then press Enter to continue...")

    elif "press_and_hold" in response:
        print("Press and hold detected.")
        handle_press_and_hold_captcha(img_path)
    elif "identifying_objects" in response:
        print("identifying_objects detected")
        handle_identifying_objects(img_path)

    else:
        print("✅ No CAPTCHA detected.")


def should_scroll_to_find(img, label, target_description):
    prompt = f"""
You are given a screenshot of a browser window.

Is the field or button labeled '{label}': '{target_description}' visible on this screen?

Respond with "yes" or "no".
"""
    response = ask_gemini(prompt, img).lower().strip()
    return response == "no"


def is_end_of_page_visible(img):
    prompt = """
You are given a full screenshot of a browser window.

Is the **bottom of the page** currently visible in this screenshot?

Respond with "yes" or "no".
"""
    response = ask_gemini(prompt, img).lower().strip()
    return response == "yes"


def scroll_page_if_needed(img, amount):
    if not is_end_of_page_visible(img):
        pyautogui.scroll(amount)
        scroll_attempts += 1
        print("🔄 Scrolled down to continue searching...")
    else:
        print("✅ Already at bottom of page. No scroll.")


def slow_scroll_page(total_scrolls=30, scroll_amount=50):
    print(f"[*] Slow scrolling {total_scrolls} times...")
    screenshots = []
    for i in range(total_scrolls):
        img_path, _, _ = save_screenshot(f"scroll_step_{i+1}")
        if not ('yes' in is_end_of_page_visible(img_path)):
            screenshots.append(img_path)
            pyautogui.scroll(-scroll_amount)
            scroll_attempts += 1
            time.sleep(2)
    return screenshots


def extract_from_screenshots(screenshots, field):
    all_extracted = []
    for idx, img_path in enumerate(screenshots):
        print(f"[*] Extracting from screenshot {idx+1}...")
        prompt = f"""
You are given a screenshot of a webpage.

Extract and list all visible {field}.

Return as a JSON list:
["item1", "item2", "item3", ...]
"""
        extracted = ask_gemini(prompt, image_path=img_path)
        try:
            extracted_list = json.loads(extracted)
            all_extracted.extend(extracted_list)
        except Exception as e:
            print(f"⚠️ Failed to parse extracted data: {e}")
            continue
    return all_extracted


def check_user_validation_needed(img_path, requirements):
    prompt = f"""
You are given a screenshot of a webpage and requirements.
Is manual user validation (like OTP) needed? Manual verification will ONLY BE needed in case of ANY OTP requirement.

Only cases with "Enter Code", "Enter OTP" etc text boxes should be considered "yes". Nothing else. Ensure that is intact.

For example, if screen is showing button to "Send OTP" and NOT enter otp - then return "no"

Any phone number addition etc DO NOT Require OTP. Only respond with yes or no. No explanations needed.

Requirements: {json.dumps(requirements, indent=2)}
"""
    response = ask_gemini(prompt, image_path=img_path)
    return response.lower().strip() == "yes"


# ====== MAIN PIPELINE ======

def execute_actions_coords(idx, action, coords, screen_size_x, screen_size_y, proxy=False):
    print(f"\n➡️ Executing Step {idx+1}: {action}")
    if coords:
        x = int(coords[0] + coords[2]/2)
        y = int(coords[1] + coords[3]/2)

    if action['action'] == 'navigate':
        temp_profile = tempfile.mkdtemp()
        url = action['url']
        url = url if url.startswith('http') else 'https://'+url
        if proxy:
            proxy_server = "10.0.136.70:3128"
            options = return_options(clean_profile_path)
            options.add_argument(f"--proxy-server={proxy_server}")
            driver = webdriver.Chrome(options=options)
            driver.get(url)

        else:
            options = return_options(clean_profile_path)
            driver = webdriver.Chrome(options=options)
            driver.get(url)

        wait_for_page_load()
        img, _, _ = save_screenshot(f"step_{idx+1}_navigated")

    elif action['action'] == 'new_tab':
        pyautogui.hotkey('ctrl', 't')  # For Windows/Linux
        wait_for_page_load()

        img, _, _ = save_screenshot(f"step_{idx+1}_newtab")

    elif action['action'] == 'tab_focus':
        index = action['target']
        if 1 <= index <= 8:
            pyautogui.hotkey('ctrl', str(index))
        elif index == 9:
            pyautogui.hotkey('ctrl', '9')  # Ctrl+9 goes to the last tab
        else:
            print("Index out of range (1-9 supported).")
        wait_for_page_load()

        img, _, _ = save_screenshot(f"step_{idx+1}_tab_focus")

    elif action['action'] == 'tab_close':
        pyautogui.hotkey('ctrl', 'w')  # For Windows/Linux
        wait_for_page_load()

        img, _, _ = save_screenshot(f"step_{idx+1}_tab_close")

    elif action['action'] == 'goto':
        url = action['url']
        url = url if url.startswith('http') else 'https://'+url
        pyautogui.hotkey('ctrl', 'l')  # Focus the address bar
        time.sleep(0.1)
        pyautogui.typewrite(url)
        pyautogui.press('enter')
        wait_for_page_load()

        img, _, _ = save_screenshot(f"step_{idx+1}_goto")

    elif action['action'] == 'tab_close':
        pyautogui.hotkey('ctrl', 'w')  # For Windows/Linux
        wait_for_page_load()

        img, _, _ = save_screenshot(f"step_{idx+1}_tab_close")

    elif action['action'] == 'go_back':
        pyautogui.hotkey('alt', 'left')
        wait_for_page_load()

        img, _, _ = save_screenshot(f"step_{idx+1}_go_back")

    elif action['action'] == 'go_forward':
        pyautogui.hotkey('alt', 'right')
        wait_for_page_load()

        img, _, _ = save_screenshot(f"step_{idx+1}_go_forward")

    elif action['action'] == 'click':
        pyautogui.moveTo(x, y, duration=1)
        pyautogui.click()
        wait_for_page_load()

        img, _, _ = save_screenshot(f"step_{idx+1}_clicked")

    elif action['action'] == 'hover':
        pyautogui.moveTo(x, y, duration=1)
        wait_for_page_load()

        img, _, _ = save_screenshot(f"step_{idx+1}_hovered")

    elif action['action'] == 'type':
        text = action['text_to_type']
        pyautogui.moveTo(x, y, duration=1)
        pyautogui.click()

        img, _, _ = save_screenshot(f"step_{idx+1}_inputbox")
        time.sleep(1)
        pyautogui.hotkey('ctrl', 'a')   # Select all text
        time.sleep(0.1)
        pyautogui.press('backspace')
        time.sleep(0.05)
        pyautogui.typewrite(text, interval=0.1)
        pyautogui.press('enter')
        time.sleep(2)
        wait_for_page_load()
        img, _, _ = save_screenshot(f"step_{idx+1}_typed")

    elif action['action'] == 'type_with_enter':
        text = action['text_to_type']
        pyautogui.moveTo(x, y, duration=1)
        pyautogui.click()

        img, _, _ = save_screenshot(f"step_{idx+1}_inputbox")
        time.sleep(1)
#         pyautogui.hotkey('ctrl', 'a')   # Select all text
#         time.sleep(0.1)
#         pyautogui.press('backspace')
#         time.sleep(0.05)
        pyautogui.typewrite(text, interval=0.1)
        pyautogui.press('enter')
        time.sleep(2)
        wait_for_page_load()
        img, _, _ = save_screenshot(f"step_{idx+1}_typed")

    elif action['action'] == 'press':
        key = action['key_to_press']
        pyautogui.press(key)
        wait_for_page_load()
        img, _, _ = save_screenshot(f"step_{idx+1}_pressed")

    elif action['action'] == 'scroll':
        direction = action.get('scroll_direction', 'down')
        amount = action.get('scroll_amount', 10)
        amount = int(amount)
        pyautogui.scroll(-amount if direction == 'down' else amount)
        time.sleep(2)
        img, _, _ = save_screenshot(f"step_{idx+1}_scrolled")

    elif action['action'] == 'extract':
        field = action['target']
        screenshots = slow_scroll_page(total_scrolls=300, scroll_amount=5)
        extracted_items = extract_from_screenshots(screenshots, field)

        print(f"📋 Extracted {len(extracted_items)} {field}:")
        for item in extracted_items:
            print("-", item)

        img , _, _= save_screenshot(f"step_{idx+1}_extract")
    elif action['action'] == 'export_file':
        pyautogui.moveTo(x, y, duration=1)
        pyautogui.click()
        downloaded_file = wait_for_download("/home/ubuntu")  # or wherever Downloads folder is

        if downloaded_file:
            moved_file = move_file_to_target(downloaded_file, action.get('target_folder', '/tmp'), action.get('new_filename'))
            img, _, _ = save_screenshot(f"step_{idx+1}_downloads")
            print(f"Exported and saved file: {moved_file}", img)
    elif action['action'] == 'otp':
        print("Please type manually")
        time.sleep(10)
    else:
        print(f"⚠️ Unknown action: {action['action']}")

    time.sleep(2)
    img,_,_ = save_screenshot(f'post_check_screen_{idx+1}')
    if detect_and_solve_captcha(img, screen_size_x, screen_size_y) != "none":
        print("✅ CAPTCHA Handling Complete.")

#     if check_user_validation_needed(img, action) and (action['action'] != 'otp'):
#         print("Please type manually")
#         time.sleep(60)

def is_end_reached(prmpt, iteration):
    img,_,_ = save_screenshot(f"end_check_{iteration}")
    check_prompt = f"""Based on the image and the user instructions, is it reached the final end of the flow.

User instructions: {prmpt}
Respond with 'yes' or 'no'. No explanations required.
"""
    response = ask_gemini(check_prompt, img)
    if 'yes' in response:
        return True
    else:
        return False

def start_video_recording(VIDEO_OUTPUT):
    os.makedirs(os.path.dirname(VIDEO_OUTPUT), exist_ok=True)
    print(f"🎥 Starting screen recording to {VIDEO_OUTPUT}...")
    return subprocess.Popen([
        "ffmpeg", "-y", "-video_size", "1920x1080", "-framerate", "10",
        "-f", "x11grab", "-i", f":99", VIDEO_OUTPUT
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

options = return_options(clean_profile_path)
proxy = None
if proxy:
    proxy_server = "10.0.136.70:3128"
    options.add_argument(f"--proxy-server={proxy_server}")

driver = webdriver.Chrome(options=options)

def navigate_to_website(url):
    driver.get(url)

# === Function to wait until page is fully loaded ===
def wait_for_page_load(timeout=15):
    def dom_ready():
        try:
            for _ in range(timeout * 2):
                state = driver.execute_script("return document.readyState;")
                if state == "complete":
                    print("✅ DOM ready")
                    return True
                time.sleep(2)
        except Exception as e:
            print(f"⚠️ DOM check error: {e}")
        return False

    dom = dom_ready()
    if dom:
        print("✅ Page load successful (DOM + network idle)")
        return True
    else:
        print("❌ Page load incomplete")
        return False

def action_execution(merchant, steps, screen_size_x, screen_size_y, holo_fallback=True):
    path = []
    step_executes = []
    history = []
    write_params = []
    images = []
    start = time.time()
    iter_check = -1
    for action_check in steps:
        iter_check+=1
        s = time.time()
        path.append(action_check)

        if action_check['action'] in ['navigate']:
            continue
        elif action_check['action'] in ['scroll', 'otp']:
            execute_actions_coords(i, action_check, [], screen_size_x, screen_size_y)
            continue
        i = action_check['step_number']

        screenshot_name, _, _ = save_screenshot(f"{merchant}_step_{str(i)}_{action_check['target']}")
        save_path = screenshot_name.split('.png')[0]+'_annotated'
        results, img_hash = detect_element_in_screenshot_updated(screenshot_name, merchant, instruction=action_check['target'], save_path=save_path, path=path, action_check=action_check, width=pyautogui.size().width, height=pyautogui.size().height, screen_size_x=screen_size_x, screen_size_y=screen_size_y, holo_fallback=holo_fallback )

        if results:
            source = results.get('source')
            bbox = results.get('bbox_click')
            execute_actions_coords(i, action_check, bbox, screen_size_x, screen_size_y)

            if 'cache' in source:
                time.sleep(2)
                continue

            if (iter_check+1)<len(steps):
                next_action = f"{steps[iter_check + 1]['target']} - {steps[iter_check + 1]['target_description']}"
            else:
                next_action = None

            if (iter_check+2)<len(steps):
                next_to_next_action = f"{steps[iter_check + 2]['target']} - {steps[iter_check + 2]['target_description']}"
            else:
                next_to_next_action = None

            current_action_desc = f"{action_check['target']} - {action_check['target_description']}"
            current_action_desc = f"{action_check['action']} - {current_action_desc}" if action_check['action']=='click' else current_action_desc

            action_success_desc = action_check['expected_outcome']

            retry = 1

            while retry<=1:
                time.sleep(2)
                post_screenshot_name, _, _ = save_screenshot(f"{merchant}_step_{str(i)}_{action_check['target']}_post")
                images.append(screenshot_name)
#                 validation_success = "success" in validator_success(screenshot_name, post_screenshot_name, current_action_desc, action_success_desc).lower()
                validation_success = multi_agent_value_estimation(current_action_desc, screenshot_name, post_screenshot_name)
                validation_score = validation_success.get('score')

                if validation_score>0.8: #or ("success" in validator(screenshot_name, post_screenshot_name, current_action_desc, next_action).lower()) or ("success" in validator(screenshot_name, post_screenshot_name, current_action_desc, next_to_next_action).lower()):
                    write_params.append((img_hash, results, action_check['target']))
#                     write_to_img_cache(img_hash, img_cache_path, results, action_check['target'])
#                     write_to_merchant_cache(merchant, screenshot_cached_path, results, action_check['target'])
                    break
                else:
                    if retry==1:
                        end = time.time()
                        print(end-start)

                        history.append({'action': action_check, 'success_flag': False, 'reason': validation_success.get('reason'), 'score': validation_score})

                        return step_executes, history, False, write_params, images
#                         raise Exception("Unable to execute action")
#                     time.sleep(5)
                    retry+=1

        # Build final results
        results_new = {
            'source': results.get('source'),
            'best_match': results.get('best_match')
        }
        e = time.time()
        print("time ", e-s)

        successfully_executed_steps = {'action': action_check, 'success_flag': True, 'results': results_new}

        step_executes.append(successfully_executed_steps)
        history.append({'action': action_check, 'success_flag': True})

        print(json.dumps(results_new, indent=2))

    end = time.time()
    print(end-start)
    return step_executes, history, True, write_params, images


def run_steps_merchant():
    data = pd.read_csv('data/mind2web_train.csv')
    action_lst = []
    all_history_memory_lst = []
    for iter, row in data.head(1).iterrows():
        start_process()
        action_dict = {}
        url = row['website'] + '.com'
        url = url if url.startswith('http') else 'https://'+url
        task = row['confirmed_task']
        key = f"{row['website']}__{row['confirmed_task']}"
        action_dict[key] = []

        screenshot_config.website = row['website']
        screenshot_config.task = task
        screenshot_dir = os.path.join(screenshot_config.base_dir, row['website'], task)

        navigate_to_website(url)
        img, _, _ = save_screenshot(f"step_{row['website']}_navigated0")
        wait_for_page_load()
        time.sleep(15)

        screen_size = ask_holo_full_screen(img)
        if screen_size:
            screen_size_x, screen_size_y = screen_size[2], screen_size[3]
        else:
            screen_size_x, screen_size_y = pyautogui.size().width, pyautogui.size().height

        if detect_and_solve_captcha(img, screen_size_x, screen_size_y) != "none":
            print("✅ CAPTCHA Handling Complete.")
        print('navigated......', url)
        print('task - ', task)
        img, _, _ = save_screenshot(f"step_{row['website']}_navigated")
        wait_for_page_load()
        # time.sleep(15)

        VIDEO_OUTPUT = screenshot_dir + '/session_recording.mp4'
        recorder_proc = start_video_recording(VIDEO_OUTPUT)

        decomposed_tasks = retrieval_augmented_decomposition(task, img)
        print('decomposed_tasks..')
        print(decomposed_tasks)

        all_history_memory = {key: []}

        for dec_task in decomposed_tasks:
            print(dec_task)
            flag_success, validation_flag = None, None
            step_executes_task = []
            start_cnt = 0
            history_task = []
            images_all = []
            holo_fallback = True
            print('not flag_success', (not flag_success))
            print('not validation_flag', (not validation_flag))
            pre_img, _, _ = save_screenshot(f"step_pre_{dec_task}")
            images_all.append(pre_img)
            while (not flag_success) or (not validation_flag):
                img, _, _ = save_screenshot(f"step_{dec_task}")
                post_img, _, _ = save_screenshot(f"step_post_{dec_task}")
                if start_cnt==0:
                    actions = retrieval_augmented_action(dec_task, img)
                else:
                    actions = retrieval_augmented_action_with_history(dec_task, images_all, history_task, validation_flag)
                    holo_fallback = True
                print(dec_task+' - actions:')
                print(actions)
                step_executes, history, flag_success, write_params, images = action_execution(row['website'], actions, screen_size_x, screen_size_y, holo_fallback)
                step_executes_task.extend(step_executes)
                images_all.extend(images)
                history_task.extend(history)
                post_img, _, _ = save_screenshot(f"step_post_{dec_task}")
#                 validation_success = "success" in validator_success(img, post_img, dec_task, "").lower()
                validation_success = multi_agent_value_estimation(dec_task, img, post_img)
                validation_score = validation_success.get('score')
                validation_flag = validation_score>=0.8
                print('not flag_success', (not flag_success))
                print('not validation_flag', (not validation_flag))
                start_cnt+=1

#             if validation_flag:
#                 for param in write_params:
#                     img_hash = param[0]
#                     results = param[1]
#                     act = param[2]
#
#                     write_to_img_cache(img_hash, img_cache_path, results, act)
#                     write_to_merchant_cache(row['website'], screenshot_cached_path, results, act)

            action_dict[key].append({dec_task: step_executes_task})
            all_history_memory[key].append({dec_task: history_task})

        action_lst.append(action_dict)
        all_history_memory_lst.append(all_history_memory)

        with open('action_lst', 'w') as f:
            json.dump(action_lst, f)

        with open('all_history_memory_lst', 'w') as f:
            json.dump(all_history_memory_lst, f)

        if recorder_proc:
            recorder_proc.terminate()
            print(f"🎬 Recording saved to {VIDEO_OUTPUT}")

        cleanup_existing_processes()

    return action_lst, all_history_memory_lst


action_lst, all_history_memory_lst = run_steps_merchant()

with open('action_lst', 'w') as f:
    json.dump(action_lst, f)

with open('all_history_memory_lst', 'w') as f:
    json.dump(all_history_memory_lst, f)
