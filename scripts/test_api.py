import requests
import json
import time
import subprocess
import os

def test_api():
    print("Testing Fake Review Detection API...")
    
    # 1. Check health endpoint
    try:
        response = requests.get("http://127.0.0.1:5000/")
        print(f"Health Check: {response.status_code}")
        print(json.dumps(response.json(), indent=2))
    except Exception as e:
        print(f"Health Check Failed: {e}")
        return

    # 2. Test Prediction endpoint
    test_data = {
        "text": "This is a wonderful product! I bought it last week and it works perfectly. Best purchase ever."
    }
    
    print("\nTesting Prediction...")
    try:
        response = requests.post(
            "http://127.0.0.1:5000/predict",
            json=test_data,
            headers={"Content-Type": "application/json"}
        )
        print(f"Status Code: {response.status_code}")
        if response.status_code == 200:
            result = response.json()
            print("API Response:")
            print(f"  Prediction: {result.get('prediction')}")
            print(f"  Authenticity Score: {result.get('authenticity_score')}")
            print(f"  Highlighted Text: {result.get('highlighted_text')[:100]}...")
        else:
            print(f"Error: {response.text}")
            
    except Exception as e:
        print(f"Prediction Request Failed: {e}")

if __name__ == "__main__":
    # Start the Flask app in the background if not already running
    # Note: In this environment, we should run it and wait for it.
    # But for a script, we'll assume the user or agent will start it.
    test_api()
