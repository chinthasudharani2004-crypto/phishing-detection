import requests
from bs4 import BeautifulSoup
import pandas as pd

def extract_features(url):

    response = requests.get(url, timeout=5)
    soup = BeautifulSoup(response.text, "html.parser")

    features = {}

    features["has_form"] = 1 if soup.find("form") else 0
    features["has_audio"] = 1 if soup.find("audio") else 0
    features["has_button"] = 1 if soup.find("button") else 0
    features["has_footer"] = 1 if soup.find("footer") else 0
    features["has_email_input"] = 1 if soup.find("input", {"type":"email"}) else 0

    # plus ALL other features used in training

    return pd.DataFrame([features])