# 🤫 AI-Based Silent Speech Translator

An AI-powered system that converts **silent lip movements into text and speech**, enabling communication without sound. This project is designed to assist **speech-impaired individuals** and enable communication in **noisy or sound-restricted environments**.

---

## 🚀 Features

* 🎥 Real-time lip movement detection using webcam
* 🧠 AI-based lip reading model (CNN + LSTM / Transformer)
* 🔤 Converts silent speech to text
* 🔊 Optional text-to-speech output
* 🌍 Scalable for multi-language support
* 📱 Responsive web interface

---

## 🛠️ Tech Stack

### 🔹 Frontend

* React.js
* HTML, CSS, JavaScript

### 🔹 Backend

* Python (Flask / FastAPI)
* OpenCV (for video processing)

### 🔹 AI / ML

* TensorFlow / PyTorch
* Lip-reading models (LipNet-inspired)

---

## 📂 Project Structure

```
AI_Silent_Speech_Translator/
│
├── backend/
│   ├── app.py
│   ├── model/
│   ├── utils/
│   └── requirements.txt
│
├── frontend/
│   ├── src/
│   └── package.json
│
├── dataset/
├── README.md
├── .gitignore
```

---

## ⚙️ Installation & Setup

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/your-username/AI_Silent_Speech_Translator.git
cd AI_Silent_Speech_Translator
```

---

### 2️⃣ Backend Setup

```bash
cd backend

# Create virtual environment
python -m venv venv

# Activate environment
venv\Scripts\activate   # Windows
# source venv/bin/activate  # Mac/Linux

# Install dependencies
pip install -r requirements.txt
```

---

### 3️⃣ Run Backend Server

```bash
python app.py
```

---

### 4️⃣ Frontend Setup

```bash
cd frontend

npm install
npm start
```

---

## 🧪 How It Works

1. Capture video input from webcam
2. Detect and extract lip region using OpenCV
3. Process frames using AI model
4. Predict text from lip movements
5. Display output (and optionally convert to speech)

---

## 📊 Future Enhancements

* 🔤 Improved model accuracy with larger datasets
* 🌐 Multi-language support
* 📱 Mobile app integration
* ☁️ Cloud deployment
* 🧏 Accessibility-focused features

---

## 🤝 Contribution

Contributions are welcome! Feel free to fork the repository and submit pull requests.

---

## 📜 License

This project is licensed under the MIT License.

---

## 👨‍💻 Author

**Kamal Barman**
BTech CSE (AIML) Student
Brainware University

---

## ⭐ Acknowledgements

* LipNet research paper
* OpenCV community
* TensorFlow / PyTorch contributors

---

## 💡 Hackathon Impact

This project aims to:

* Empower speech-impaired individuals
* Enable silent communication
* Improve accessibility using AI

---

⭐ If you like this project, don’t forget to give it a star!
