from ibm_watsonx_ai import Credentials
from ibm_watsonx_ai.foundation_models import ModelInference
from pydantic import BaseModel, Field, ValidationError
from typing import List, Optional
import json
import os
import shutil
import io
import unittest
from unittest.mock import patch

FILEPATH = 'structured_restaurant_data.json'
BACKUP_PATH = 'structured_restaurant_data.json.bak'
EXAMPLE_RESTAURANT_PARAGRAPH = 'Down in **Santa Monica**, **Mar de Cortez** serves as a **sun-drenched**, **casual taqueria** specializing in **Baja-style seafood**. With a **4.2/5** rating, it captures the salt-air energy of the coast through its signature beer-battered snapper tacos and zesty octopus ceviche, making it a premier spot for open-air dining near the pier. Price range:' 

def load_data(file_path):
    if os.path.exists(file_path):
        with open(file_path, "r") as f:
            return json.load(f)
    return []

def save_data(file_path, data):
    with open(file_path, "w") as f:
        json.dump(data, f, indent=4)

def show_restaurant_card(res, idx):
    print(f"\n--- Restaurant #{idx} ---")
    for key, value in res.items():
        print(f"{key}: {value}")

# Prompt for structuring restaurant data
def restaurant_data_structure_prompt_generation(restaurant_paragraph):
    system_msg = """
    You are a data extraction assistant.

    Extract structured information from restaurant descriptions.
    Output ONLY valid JSON.
    """

    prompt_txt = f"""
    Extract the following fields and return JSON:
    - name
    - location
    - type
    - food_style
    - rating (float)
    - price_range (convert $ → integer)
    - signatures (list)
    - vibe
    - environment
    - shortcomings (list)

    Restaurant description:
    {restaurant_paragraph}
    """

    return system_msg, prompt_txt


# LLM call
def llm_model(system_msg, prompt_txt, params=None):
    model_id = "ibm/granite-4-h-small"
    project_id = "skills-network"

    credentials = Credentials(
        url="https://us-south.ml.cloud.ibm.com"
        # add api_key if running locally
    )

    model = ModelInference(
        model_id=model_id,
        credentials=credentials,
        project_id=project_id,
        params=params or {"max_tokens": 500}
    )

    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": prompt_txt}
    ]

    response = model.chat(messages=messages)
    return response["choices"][0]["message"]["content"]


# JSON repair prompt
def JSON_auto_repair_prompts(response, error_message):
    system_msg = """
    You are a JSON repair expert.
    Return ONLY valid JSON. No explanations.
    """

    prompt_txt = f"""
    Invalid JSON:
    {response}

    Error:
    {error_message}

    Fix the JSON and return only valid JSON.
    """

    return system_msg, prompt_txt


# Main pipeline
def new_data_entry_process(paragraph, itemId):

    # Step 1: generate initial output
    system_msg, prompt_txt = restaurant_data_structure_prompt_generation(paragraph)
    response = llm_model(system_msg, prompt_txt)

    # Step 2: validate + repair loop
    while True:
        try:
            parsed = json.loads(response)
            break
        except Exception as e:
            repair_sys, repair_prompt = JSON_auto_repair_prompts(response, str(e))
            response = llm_model(repair_sys, repair_prompt)

    # Step 3: add itemId
    parsed["itemId"] = itemId

    # Step 4: load existing data
    if os.path.exists(FILEPATH):
        with open(FILEPATH, "r") as f:
            data = json.load(f)
    else:
        data = []

    # Step 5: append new entry
    data.append(parsed)

    # Step 6: save back
    with open(FILEPATH, "w") as f:
        json.dump(data, f, indent=4)

    return parsed

    
def manage_restaurants(file_path, backup_path):
    while True:
        data = load_data(file_path)

        print(f"\n🏨 RESTAURANT DATABASE | Records: {len(data)}")
        print("1. Browse All (Names)")
        print("2. View Detailed Record")
        print("3. Add New Restaurant")
        print("4. Edit Restaurant Info")
        print("5. Delete Restaurant")
        print("6. Exit")

        choice = input("\nAction: ")

        if choice == '1':
            print("\n--- Current Listings ---")
            for i, res in enumerate(data):
                name = res.get("name", "N/A")
                print(f"{i}: {name}")

        elif choice == '2':
            try:
                idx = int(input("Enter record index: "))
                if 0 <= idx < len(data):
                    show_restaurant_card(data[idx], idx)
                else:
                    print("invalid index.")
            except:
                print("invalid index.")

        elif choice in ['3', '4', '5']:
            print("\n❗ SECURITY WARNING: You are entering write-mode.")
            print("Changes will be saved to the database immediately.")
            confirm = input("Are you sure? (type 'yes' to proceed): ").lower()
            if confirm != 'yes':
                print("Operation cancelled.")
                continue

            if choice == '3':  # ADD
                itemId = 1000000 + len(data) + 1

                paragraph = input("Enter new restaurant description:\n")

                new_entry = new_data_entry_process(paragraph, itemId)

                data.append(new_entry)
                save_data(file_path, data)

                print("✅ Restaurant added.")

            elif choice == '4':  # EDIT
                try:
                    idx = int(input("Enter record index to edit: "))
                    if 0 <= idx < len(data):
                        record = data[idx]

                        for key in record:
                            new_val = input(f"{key} ({record[key]}): ")
                            if new_val.strip() != "":
                                record[key] = new_val

                        data[idx] = record
                        save_data(file_path, data)

                        print("✅ Record updated.")
                    else:
                        print("invalid index.")
                except:
                    print("invalid index.")

            elif choice == '5':  # DELETE
                try:
                    idx = int(input("Enter record index to delete: "))
                    if 0 <= idx < len(data):
                        data.pop(idx)
                        save_data(file_path, data)
                        print("✅ Record deleted.")
                    else:
                        print("invalid index.")
                except:
                    print("invalid index.")

        elif choice == '6':
            break
        else:
            print("Invalid input.")


# RUN in case running this file 
if __name__ == "__main__":
    manage_restaurants(FILEPATH, BACKUP_PATH)

class TestRestaurantDatabase(unittest.TestCase):
    
    def setUp(self):
        """Create a temporary clean database for testing."""
        self.test_file = 'structured_restaurant_data_unit_test.json'
        self.test_file_backup = 'structured_restaurant_data_unit_test.json.bak'
        self.initial_data = [{"name": "Test Cafe", "location": "Test City"}]
        with open(self.test_file, 'w') as f:
            json.dump(self.initial_data, f)

    def tearDown(self):
        """Clean up the test file after tests."""
        if os.path.exists(self.test_file):
            os.remove(self.test_file)
        if os.path.exists(self.test_file_backup):
            os.remove(self.test_file_backup)

    @patch('builtins.input')
    @patch('sys.stdout', new_callable=io.StringIO)
    def test_add_and_delete_restaurant_success(self, mock_stdout, mock_input):
        """
        Test Scenario: Add a new restaurant.
        Inputs: '3' (Add), 'yes' (Confirm), 'New Burger Joint', '6' (Exit)
        """
        # We mock the sequence of user inputs
        mock_restaurant = 'The Copper Sprout is a high-concept, Modern Appalachian farm-to-table destination that blends an industrial-chic aesthetic with rustic forest charm, featuring reclaimed wood and amber lighting to create a sophisticated yet cozy vibe. Priced in the $$ category, the menu celebrates seasonal foraging and local heritage, headlined by signature dishes like Cast-Iron Smoked Trout with pickled fiddlehead ferns and hand-foraged Wild Mushroom Risotto with aged goat cheese. The experience is designed to be intimate and earthy, making it a premier spot for those seeking high-quality, smokehouse-influenced cuisine in a refined, atmospheric setting.'
        mock_input.side_effect = ['3', 'yes', mock_restaurant, '6']
        
        # Run the app
        try:
            manage_restaurants(self.test_file, self.test_file_backup)
        except SystemExit:
            pass # Handle exit if your script uses sys.exit()

        # Check if the data was actually saved
        with open(self.test_file, 'r') as f:
            data = json.load(f)
        
        print(data)
        self.assertEqual(len(data), 2)
        self.assertIn("✅ Restaurant added.", mock_stdout.getvalue())

        mock_input.side_effect = ['5', 'yes', 1, '6']
        
        # Run the app
        try:
            manage_restaurants(self.test_file, self.test_file_backup)
        except SystemExit:
            pass # Handle exit if your script uses sys.exit()

        # Check if the data was actually saved
        with open(self.test_file, 'r') as f:
            data = json.load(f)
        
        print(data)
        self.assertEqual(len(data), 1)

    @patch('builtins.input')
    @patch('sys.stdout', new_callable=io.StringIO)
    def test_delete_security_cancel(self, mock_stdout, mock_input):
        """
        Test Scenario: Try to delete but say 'no' to security warning.
        Inputs: '5' (Delete), 'no' (Cancel), '6' (Exit)
        """
        mock_input.side_effect = ['5', 'no', '6']
        
        manage_restaurants(self.test_file, self.test_file_backup)
        
        with open(self.test_file, 'r') as f:
            data = json.load(f)
        
        self.assertEqual(len(data), 1) # Data should remain unchanged
        self.assertIn("Operation cancelled.", mock_stdout.getvalue())
        
# un comment the following code to test the python file 
#if __name__ == "__main__":
#    unittest.main() # Unit Test
    # manage_restaurants(FILEPATH, BACKUP_PATH) # Actual UI Call
