import os
from pathlib import Path

import joblib
import gradio as gr

BASE_DIR = Path(__file__).resolve().parent
cv = joblib.load(BASE_DIR / 'cv.pkl')
model = joblib.load(BASE_DIR / 'model.pkl')

def Predict(headline):
  return model.predict(cv.transform([headline]))[0]

demo = gr.Interface(fn=Predict, inputs="text", outputs="text")

if __name__ == '__main__':
  demo.launch(server_name='0.0.0.0', server_port=int(os.environ.get('PORT', 7860)))
