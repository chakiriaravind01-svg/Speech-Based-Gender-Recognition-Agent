# Speech-Based Gender Recognition AI Agent

This project is a modern Streamlit application for loading a pre-trained gender recognition model and making predictions from acoustic voice features.

## Structure

```text
Speech_Gender_Recognition/
├── app.py
├── gender_model.pkl
├── scaler.pkl
├── requirements.txt
├── assets/
├── utils.py
├── README.md
```

## Run locally

```bash
cd Speech_Gender_Recognition
pip install -r requirements.txt
streamlit run app.py
```

## Notes

- The app does not train any model.
- It loads the supplied model and scaler artifacts from the project folder.
- Prediction history is stored in a CSV file named prediction_history.csv.
