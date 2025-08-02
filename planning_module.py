from chromadb import Client
from sentence_transformers import SentenceTransformer
import json
import numpy as np
from utils import *
import pandas as pd


retrieval_model = SentenceTransformer('all-MiniLM-L6-v2')
client = Client()

def make_json_serializable(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {k: make_json_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [make_json_serializable(v) for v in obj]
    else:
        return obj

def add_to_kb(exemplar):
    try:
        collection = client.create_collection('rada_knowledge_base_v4')

        emb = retrieval_model.encode(exemplar["task_description"])

        # Clean exemplar to make it JSON serializable
        serializable_exemplar = make_json_serializable(exemplar)

        collection.add(
            documents=[json.dumps(serializable_exemplar)],
            embeddings=[emb],
            metadatas=[exemplar["meta"]],
            ids=[exemplar["meta"]["website"] + "_" + exemplar["task_description"]],
        )
    except:
        print(end='')

def build_vector_db_mind2web():
    data = pd.read_csv('data/mind2web_train.csv')
    kb = data.drop(
        ['annotation_id'], axis=1).rename(columns={'confirmed_task': 'task_description', 'action_reprs': 'actions'}).to_dict(orient='records')
    kb2 = []
    for ex in kb:
        kb2.append({
            'task_description': ex['task_description'],
            'actions': ex['actions'],
            'meta': {
                'domain': ex['domain'],
                'subdomain': ex['subdomain'],
                'website': ex['website']
            },
        })
    for ex in kb2:
        add_to_kb(ex)


def retrieve_documents(query, domain=None):
    collection = client.get_collection('rada_knowledge_base_v4')

    query_emb = retrieval_model.encode(query)
    if domain:
        results = collection.query(
            query_embeddings=[query_emb],
            n_results=5,
            where={"domain": domain}       # only look in specific domains if wanted
        )
    else:
        results = collection.query(
            query_embeddings=[query_emb],
            n_results=5,
        )
    return results['documents'][0]


def retrieval_augmented_decomposition(instruction, image_path):
    docs = retrieve_documents(instruction)
    print('Retrieved top document - ')
    print(docs[0])
    print('\n\n')
    guidelines = (
    f"""Input:
You will now be presented with several trajectories from similar tasks. Use these as references to understand the typical structure of related websites and to observe which action sequences are executable and lead to success.

{json.dumps(docs)}

Your objective:
- Decompose the given task into a comprehensive set of high-level Subtasks. Each subtask should capture a distinct aspect of the task—no detail should be missed. Be meticulous:

- Include every nuance, filter, and constraint.

- Represent each filter (e.g., size, color, brand) as a separate subtask, even if they relate to the same feature.

- Structure matters: subtasks should follow a logical, executable order.

- Include extraction of info as a subtask if required. For example, if any particular item/info needs to be fetched, extraction will be a step

- In case of selecting any reservation date type filters, ensure the date is in future from current date. For example, if date is "March 20" and current date is "June 18, 2025", March 20 should be in 2026.

- Use retrieved trajectories presented appropriately and decompose such that no detail is missed

Format:
Begin each subtask with [Subtask] and end it with a newline. Conclude your output with EOS.

Here is the task -
"""
)
    decomposed_tasks = ask_gemini(guidelines+'\n'+instruction, image_path)
    decomposed_tasks = [i.split('\n')[0] for i in decomposed_tasks.split('[Subtask] ') if i!='']
    return decomposed_tasks

def retrieval_augmented_action(instruction, image_path):
    docs = retrieve_documents(instruction)
    guidelines = (
f"""Now, you will be presented with a few trajectories of similar tasks. You can refer to them to understand what structure similar websites have, and what action trajectories are likely to be executable and successful.

{json.dumps(docs)}

Your goal is to output list of actions required to perform the given a task till completion.

Action space contains:
click: Interact with an element on the page - can be checkbox click, filter click etc
type: Input text into a search/form/address/input field or text area.
type_with_enter: Dropdown kind of "text" field only
press: Simulate pressing a specific key.
scroll: Navigate the page vertically.
extract: Extract info from webpage
hover: Hover on an element on the page
new_tab: Open a new tab.
tab_focus: [index] Focus on the i-th tab.
tab_close: Close current tab.
goto: [url] as target. Go to url.
go_back: Click back.
go forward: Click forward

Your response must be a JSON array of planned actions. Each action object must contain the following keys, with None used for irrelevant keys:

step_number: A sequential integer for each action.

action: The type of action (click, type, type_with_enter, press, scroll, extract, hover).

target: A unique identifier for the element to interact with (e.g., id, name, aria-label). If no element is targeted (like with press or scroll), set this to None.

target_description: A concise, human-readable description of the target (e.g., "Submit Order Button," "Email Address Field"). Mention each and every detail like dropdown from given set etc.

text_to_type: The specific text to input, only for the type action.

key_to_press: The key to simulate, only for the press action (e.g., "Enter," "Escape").

scroll_direction: The direction to scroll (up or down), only for the scroll action.

scroll_amount: The number of pixels to scroll, only for the scroll action.

expected_outcome: Outcome expected for the action taken.

If the task is completed or cannot be solved with the available actions, return an empty JSON array [].

Note:
- Use retrieved trajectories presented appropriately and return all appropriate action till the goal is fully achieved based on the retrieved trajectory and current state

JSON Format:

[
  {{
    "step_number": 1,
    "action": "type",
    "target": "search-bar",
    "target_description": "Search bar on top of the webpage",
    "text_to_type": "women's one piece swimsuits",
    "key_to_press": "Enter",
    "scroll_direction": null,
    "scroll_amount": null,
    "expected_outcome": "women's one piece swimsuits should be entered in search-bar"
  }},
  {{
    "step_number": 2,
    "action": "click",
    "target": "plus size",
    "target_description": "plus size",
    "text_to_type": null,
    "key_to_press": null,
    "scroll_direction": null,
    "scroll_amount": null,
    "expected_outcome": "plus size should be clicked and filtered"
  }}
]

Here is the task -
"""

)
    actions = ask_gemini(guidelines+'\n'+instruction, image_path)
    return json.loads(actions)

def retrieval_augmented_action_with_history(instruction, images, history, verified):
    docs = retrieve_documents(instruction)
    state = (
f"""Your goal is to output list of actions required to perform the given a task till completion.

Action space contains:
click: Interact with an element on the page - can be checkbox click, filter click etc
type: Input text into a search/form/address/input field or text area.
type_with_enter: Dropdown kind of "text" field only
press: Simulate pressing a specific key.
scroll: Navigate the page vertically.
extract: Extract info from webpage
hover: Hover on an element on the page
new_tab: Open a new tab.
tab_focus: [index] Focus on the i-th tab.
tab_close: Close current tab.
goto: [url] as target. Go to url.
go_back: Click back.
go forward: Click forward
"""
    )
    output_format = """
Your response must be a JSON array of planned actions. Each action object must contain the following keys, with None used for irrelevant keys:

step_number: A sequential integer for each action.

action: The type of action (click, type, type_with_enter, press, scroll, extract, hover).

target: A unique identifier for the element to interact with (e.g., id, name, aria-label). If no element is targeted (like with press or scroll), set this to None.

target_description: A concise, human-readable description of the target (e.g., "Submit Order Button," "Email Address Field"). Mention each and every detail like dropdown from given set etc.

text_to_type: The specific text to input, only for the type action.

key_to_press: The key to simulate, only for the press action (e.g., "Enter," "Escape").

scroll_direction: The direction to scroll (up or down), only for the scroll action.

scroll_amount: The number of pixels to scroll, only for the scroll action.

expected_outcome: Outcome expected for the action taken.

If the task is completed or cannot be solved with the available actions, return an empty JSON array [].

JSON Format:

[
  {{
    "step_number": 1,
    "action": "type",
    "target": "search-bar",
    "target_description": "Search bar on top of the webpage",
    "text_to_type": "women's one piece swimsuits",
    "key_to_press": "Enter",
    "scroll_direction": null,
    "scroll_amount": null,
    "expected_outcome": "women's one piece swimsuits should be entered in search-bar"
  }},
  {{
    "step_number": 2,
    "action": "click",
    "target": "plus size",
    "target_description": "plus size",
    "text_to_type": null,
    "key_to_press": null,
    "scroll_direction": null,
    "scroll_amount": null,
    "expected_outcome": "plus size should be clicked and filtered"
  }}
]

Here is the task -
"""

    reflection = None

    if not verified:
        reflection_prompt = f"""You are given list of screenshots along with the action taken to achieve subsequent state and so on. Last screenshot is the final state of the web page.

        Reflect on failure: what went wrong and what should the agent do differently next?

        Rules for reflection: It is possible that the action selected previously was correct but it wasn't performed correctly by the model. In this case, mention that fallback model should be used instead. In case fallback method is already used, change approach. Think step by step

        goal - {instruction}

        recent history of actions with last entry being latest action taken - {history}
        """
        reflection = ask_gemini(reflection_prompt, images)
        print('reflection - ', reflection)


    prompt = f"""
Subgoal: {instruction}
Current environment: {state}
Retrieved memory: {docs}
Recent failures/actions: {history}
Output format: {output_format}
Reflection on failures: {"None" if reflection is None else reflection}
Reflect: If any step failed recently, how would you revise the plan? Use history, current envt, subgoal and Reflection on failures to revise plan.
What should be the next action(s)?
"""
    actions = ask_gemini(prompt, images[-1])

    return json.loads(actions)


build_vector_db_mind2web()
