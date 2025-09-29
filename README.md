1. 🌸 Iris Flower Prediction & Visualization

This project is a **Streamlit web app** that provides **data analysis, visualization, and classification of Iris flowers**.  
It uses a **Random Forest Classifier** to predict the species based on input features (sepal length, sepal width, petal length, petal width).  

The app also includes a **chat-based prediction interface**, interactive visualizations, and dataset exploration tools.

2. ✨ Features

- 📊 **Data Analysis Page**  
  - View top/bottom rows, column names, dataset shape, missing values.  
  - Explore statistical measures: mean, median, variance, skewness, kurtosis, etc.  
  - Download results as CSV.  

- 🎨 **Visualization Page**  
  - Generate dynamic plots: scatter, line, bar, histogram, KDE, box, violin, pair plot, heatmap.  
  - Customize figure size and color palettes.  

- 🔮 **Prediction Page**  
  - Chat-based interface to input measurements and get predicted Iris species.  
  - Shows model accuracy and prediction probabilities for each species.  

- 🌟 **Modern UI/UX**  
  - Styled with custom CSS for a polished look.  
  - Sidebar navigation, styled buttons, metrics, and chat bubbles.  

3. 🛠️ Tech Stack

- **Python 3.8+**
- **Streamlit** – UI framework  
- **Pandas, NumPy** – Data analysis  
- **Matplotlib, Seaborn** – Visualizations  
- **Scikit-learn** – Machine learning (Random Forest)  

4. 📂 Project Structure

iris-flower-prediction/
│── app.py # Main Streamlit app
│── Iris.csv # Dataset (Iris flower measurements)
│── requirements.txt # Dependencies
│── README.md # Documentation
│── .gitignore # Ignore unnecessary files

5. 🚀 Getting Started

 1. Clone the repository:

git clone https://github.com/<your-username>/iris-flower-prediction.git
cd iris-flower-prediction

2. Install dependencies:

pip install -r requirements.txt

3. Run the app:

streamlit run app.py

6. 📊 Dataset:

File: Iris.csv

Features:
SepalLengthCm
SepalWidthCm
PetalLengthCm
PetalWidthCm

Target:
Species (Setosa, Versicolor, Virginica)

7. 📈 Model Info:

Algorithm: Random Forest Classifier
Split: 80% training, 20% testing
Accuracy: ~95% (varies slightly)

Outputs:
Predicted species
Probability distribution for all classes
