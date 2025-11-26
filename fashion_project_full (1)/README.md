# FashionMNIST — CV Evaluation & Interpretability Project

This project demonstrates training, evaluation, interpretability (Grad-CAM), robustness testing, simple fairness checks, and a Streamlit dashboard on the FashionMNIST dataset.

Quickstart:
1. Create & activate virtualenv:
   python -m venv venv
   source venv/bin/activate   # Windows: venv\Scripts\activate
   pip install -r requirements.txt

2. Train (quick demo):
   python train_and_evaluate.py --epochs 2 --batch-size 128

3. Generate Grad-CAM:
   python grad_cam.py --model-path artifacts/model.pth --output-dir artifacts/gradcam

4. Run robustness and fairness checks:
   python robustness_test.py --model-path artifacts/model.pth --noise-std 0.1 --blur-radius 1.0
   python fairness_analysis.py --model-path artifacts/model.pth

5. Create summary:
   python generate_summary.py
   # summary at artifacts/one_on_one_summary.md

6. Optional: Launch dashboard:
   streamlit run dashboard_streamlit.py
