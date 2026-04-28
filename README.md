# 🏥 DiaPlus: AI-Powered Diabetes Risk Predictor & Health Guide

![DiaPlus Banner](app_home.png)

DiaPlus is a premium, machine-learning-driven health assessment tool designed to predict diabetes risk with high accuracy and provide personalized medical guidance. Built with a futuristic medical dashboard aesthetic, it bridges the gap between clinical data and actionable health solutions.

---

## 🌟 Key Features

- **🩺 Intelligent Risk Assessment**: Utilizes a **Random Forest Classifier** trained on clinical data to predict diabetes probability.
- **🎨 Premium Medical UI**: A unique, high-end "Clinical Dashboard" interface featuring glassmorphism, teal accents, and heartbeat pulse animations.
- **🛡️ Personalized Guidance**:
  - **Precautions**: Immediate steps to mitigate risk.
  - **Solutions**: Long-term lifestyle and wellness strategies.
  - **Medical Aids**: Recommended tools (Glucometers, CGMs, trackers) for health management.
- **📊 Interactive Multi-step Form**: A user-friendly 8-step guided process for entering clinical parameters.
- **⚡ Performance Optimized**: Real-time predictions with model caching for instant results.

---

## 🛠️ Tech Stack

- **Frontend**: [Streamlit](https://streamlit.io/) (Custom CSS for Medical Dashboard)
- **Machine Learning**: [Scikit-Learn](https://scikit-learn.org/) (Random Forest)
- **Data Handling**: [Pandas](https://pandas.pydata.org/), [NumPy](https://numpy.org/)
- **Design**: Glassmorphism, Google Fonts (Plus Jakarta Sans)

---

## 🚀 Installation & Usage

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/diaplus.git
cd diaplus
```

### 2. Install Dependencies
```bash
pip install streamlit pandas numpy scikit-learn
```

### 3. Run the Application
```bash
streamlit run app.py
```

---

## 📸 Screenshots

| Home Dashboard | Results & Recommendations |
| :---: | :---: |
| ![Home](app_home.png) | ![Results](app_results.png) |

---

## 🧠 How it Works

The system follows a three-layer architecture:
1.  **Data Layer**: Collects 8 critical health parameters (Glucose, BMI, BP, etc.).
2.  **Intelligence Layer**: Processes data through a Random Forest model (N=100 estimators) to calculate risk probability.
3.  **Recommendation Layer**: Maps the prediction results to a curated database of medical precautions and aids.

---

## 📂 Project Structure

```text
diaplus/
├── app.py                # Main application logic & UI
├── data_load.py          # Data processing & model verification
├── diabetes (1).csv      # Clinical dataset (Pima Indians Diabetes)
├── research_paper.tex    # Full IEEE Research Paper (LaTeX)
├── assets/               # UI Assets & Screenshots
│   ├── Logo.png
│   ├── medical_background_v2.png
│   ├── system_model.png
│   └── ...
└── README.md             # Project Documentation
```

---

## 📄 Research Paper
A comprehensive **IEEE-format research paper** detailing the methodology, architecture, and results of this project is included as `research_paper.tex`.

---

## 🤝 Contributing
Contributions are welcome! If you have ideas for new features or improvements, feel free to fork the repo and submit a pull request.

## 📝 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---
**Disclaimer**: *This tool is for educational and screening purposes only. It does not replace professional medical diagnosis.*
