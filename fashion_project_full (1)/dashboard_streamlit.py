#!/usr/bin/env python3
import streamlit as st, os, json
st.title('FashionMNIST — CV Evaluation & Interpretability Dashboard')
st.markdown('Artifacts from artifacts/ (run training and analysis scripts first).')
if os.path.exists('artifacts/metrics.json'):
    with open('artifacts/metrics.json') as f:
        metrics=json.load(f)
    st.metric('Test Accuracy', metrics.get('accuracy','N/A'))
if os.path.exists('artifacts/confusion_matrix.png'):
    st.image('artifacts/confusion_matrix.png', caption='Confusion Matrix')
if os.path.exists('artifacts/sample_predictions.png'):
    st.image('artifacts/sample_predictions.png', caption='Sample Predictions')
if os.path.exists('artifacts/gradcam'):
    imgs=[f for f in os.listdir('artifacts/gradcam') if f.endswith('.png')]
    if imgs:
        sel=st.selectbox('Grad-CAM images', imgs)
        st.image(os.path.join('artifacts/gradcam', sel), caption=sel)
if os.path.exists('artifacts/robustness.json'):
    st.markdown('### Robustness')
    with open('artifacts/robustness.json') as f:
        rob=json.load(f)
    st.write(rob)
if os.path.exists('artifacts/fairness.json'):
    st.markdown('### Fairness (brightness groups)')
    with open('artifacts/fairness.json') as f:
        fair=json.load(f)
    st.write(fair)
st.sidebar.header('Notes')
st.sidebar.markdown('- Run train_and_evaluate.py then the analysis scripts.')
