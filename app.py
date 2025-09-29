import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from datetime import datetime
import io

# Set page config for wide layout and custom title/icon
st.set_page_config(page_title="Iris Flowers Classification", page_icon="🌸", layout="wide")

# Custom CSS for styling
st.markdown("""
    <style>
    /* General styling */
    body {
        font-family: 'Open Sans', sans-serif;
        background-color: #F5F5F5;
        color: #333333;
    }
    .stApp {
        background-color: #F5F5F5;
    }
    h1, h2, h3 {
        font-family: 'Roboto', sans-serif;
        color: #4B0082;
    }
    /* Sidebar styling */
    .css-1lcbmhc { /* Sidebar class */
        background-color: #228B22;
        color: white;
    }
    .css-1lcbmhc .stSelectbox label {
        color: white;
        font-weight: bold;
    }
    /* Button styling */
    .stButton>button {
        background-color: #4B0082;
        color: white;
        border-radius: 8px;
        padding: 10px 20px;
        font-weight: bold;
    }
    .stButton>button:hover {
        background-color: #FFD700;
        color: #333333;
    }
    /* Chat message styling */
    .stChatMessage.user {
        background-color: #E6E6FA;
        border-radius: 10px;
        padding: 10px;
        margin: 5px;
    }
    .stChatMessage.assistant {
        background-color: #90EE90;
        border-radius: 10px;
        padding: 10px;
        margin: 5px;
    }
    /* Table styling */
    .stDataFrame {
        border: 1px solid #4B0082;
        border-radius: 5px;
    }
    /* Metric styling */
    .stMetric {
        background-color: #FFFFFF;
        border: 1px solid #4B0082;
        border-radius: 5px;
        padding: 10px;
    }
    </style>
""", unsafe_allow_html=True)

# Load the dataset from file
@st.cache_data
def load_data():
    df = pd.read_csv("Iris.csv")
    df = df.drop('Id', axis=1)
    return df

df = load_data()

# Train the model
@st.cache_resource
def train_model():
    X = df.drop('Species', axis=1)
    y = df['Species']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    return model, accuracy

model, accuracy = train_model()

# Sidebar with navigation
st.sidebar.title("Iris Flowers Classification")
st.sidebar.markdown("Explore and predict Iris species with style! 🌸")
page = st.sidebar.selectbox("Select Page", ["Analysis", "Visualization", "Prediction"], format_func=lambda x: f"📊 {x}")

# Analysis Page
if page == "Analysis":
    st.title("Data Analysis Page")
    st.markdown("Analyze the Iris dataset with various metrics. The full dataset is hidden; only query results are shown.")

    # Group analyses in expanders
    with st.expander("Basic Information", expanded=True):
        analysis_options = [
            "Top 5 Rows (Head)",
            "Bottom 5 Rows (Tail)",
            "Column Names",
            "Shape of Dataset",
            "Size of Dataset",
            "Missing Values"
        ]
        selected_basic = st.selectbox("Select Basic Analysis", analysis_options)

        if selected_basic == "Top 5 Rows (Head)":
            st.dataframe(df.head(5), use_container_width=True)
        elif selected_basic == "Bottom 5 Rows (Tail)":
            st.dataframe(df.tail(5), use_container_width=True)
        elif selected_basic == "Column Names":
            st.write("**Columns:** " + ", ".join(df.columns.tolist()))
        elif selected_basic == "Shape of Dataset":
            st.metric("Dataset Shape", f"{df.shape[0]} rows, {df.shape[1]} columns")
        elif selected_basic == "Size of Dataset":
            st.metric("Dataset Size", f"{df.size} elements")
        elif selected_basic == "Missing Values":
            st.write(df.isnull().sum())

        # Download button for results
        if selected_basic in ["Top 5 Rows (Head)", "Bottom 5 Rows (Tail)", "Missing Values"]:
            csv = df.head(5).to_csv(index=False) if selected_basic == "Top 5 Rows (Head)" else \
                  df.tail(5).to_csv(index=False) if selected_basic == "Bottom 5 Rows (Tail)" else \
                  df.isnull().sum().to_frame().to_csv(index=True)
            st.download_button("Download Results as CSV", csv, f"{selected_basic.lower().replace(' ', '_')}.csv", "text/csv")

    with st.expander("Statistical Measures"):
        stat_options = [
            "Summary Statistics (Describe)",
            "Mean of Numeric Columns",
            "Mode of Columns",
            "Median of Numeric Columns",
            "Standard Deviation",
            "Variance",
            "Skewness",
            "Kurtosis",
            "Unique Values (Species)"
        ]
        selected_stat = st.selectbox("Select Statistical Analysis", stat_options)

        if selected_stat == "Summary Statistics (Describe)":
            st.dataframe(df.describe(), use_container_width=True)
        elif selected_stat == "Mean of Numeric Columns":
            st.dataframe(df.mean(numeric_only=True), use_container_width=True)
        elif selected_stat == "Mode of Columns":
            st.dataframe(df.mode(dropna=True), use_container_width=True)
        elif selected_stat == "Median of Numeric Columns":
            st.dataframe(df.median(numeric_only=True), use_container_width=True)
        elif selected_stat == "Standard Deviation":
            st.dataframe(df.std(numeric_only=True), use_container_width=True)
        elif selected_stat == "Variance":
            st.dataframe(df.var(numeric_only=True), use_container_width=True)
        elif selected_stat == "Skewness":
            st.dataframe(df.skew(numeric_only=True), use_container_width=True)
        elif selected_stat == "Kurtosis":
            st.dataframe(df.kurt(numeric_only=True), use_container_width=True)
        elif selected_stat == "Unique Values (Species)":
            st.write(df['Species'].value_counts())

        # Download button for statistical results
        if selected_stat not in ["Unique Values (Species)"]:
            csv = df.describe().to_csv() if selected_stat == "Summary Statistics (Describe)" else \
                  df.mean(numeric_only=True).to_frame().to_csv() if selected_stat == "Mean of Numeric Columns" else \
                  df.mode(dropna=True).to_csv() if selected_stat == "Mode of Columns" else \
                  df.median(numeric_only=True).to_frame().to_csv() if selected_stat == "Median of Numeric Columns" else \
                  df.std(numeric_only=True).to_frame().to_csv() if selected_stat == "Standard Deviation" else \
                  df.var(numeric_only=True).to_frame().to_csv() if selected_stat == "Variance" else \
                  df.skew(numeric_only=True).to_frame().to_csv() if selected_stat == "Skewness" else \
                  df.kurt(numeric_only=True).to_frame().to_csv()
            st.download_button("Download Results as CSV", csv, f"{selected_stat.lower().replace(' ', '_')}.csv", "text/csv")

# Visualization Page
elif page == "Visualization":
    st.title("Data Visualization Page")
    st.markdown("Create custom visualizations with dynamic options. Select appropriate columns for valid plots.")

    # Set Seaborn theme for consistent styling
    sns.set_theme(style="whitegrid", palette="viridis")

    graph_options = ["Scatter Plot", "Line Plot", "Bar Plot", "Histogram", "Box Plot", "Violin Plot", "KDE Plot", "Count Plot", "Pair Plot", "Correlation Heatmap"]
    selected_graph = st.selectbox("Select Graph Type", graph_options)

    numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns.tolist()
    all_cols = df.columns.tolist()

    # Plot customization options
    col1, col2, col3 = st.columns(3)
    with col1:
        palette = st.selectbox("Select Color Palette", ["viridis", "magma", "inferno", "plasma"])
    with col2:
        fig_width = st.slider("Figure Width", 5, 15, 8)
    with col3:
        fig_height = st.slider("Figure Height", 3, 10, 6)

    if selected_graph in ["Scatter Plot", "Line Plot", "Bar Plot"]:
        col1, col2 = st.columns(2)
        with col1:
            x_col = st.selectbox("Select X-axis Column", all_cols, key="x_axis")
        with col2:
            y_col = st.selectbox("Select Y-axis Column", numeric_cols if selected_graph != "Bar Plot" else all_cols, key="y_axis")
        hue_option = st.checkbox("Color by Species (Hue)")

        if st.button("Generate Graph"):
            if selected_graph != "Bar Plot" and y_col not in numeric_cols:
                st.error("Y-axis must be numeric for this plot type.")
            else:
                with st.spinner("Generating plot..."):
                    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
                    sns.set_palette(palette)
                    if hue_option:
                        sns.scatterplot(data=df, x=x_col, y=y_col, hue='Species', ax=ax) if selected_graph == "Scatter Plot" else \
                        sns.lineplot(data=df, x=x_col, y=y_col, hue='Species', ax=ax) if selected_graph == "Line Plot" else \
                        sns.barplot(data=df, x=x_col, y=y_col, hue='Species', ax=ax)
                    else:
                        sns.scatterplot(data=df, x=x_col, y=y_col, ax=ax) if selected_graph == "Scatter Plot" else \
                        sns.lineplot(data=df, x=x_col, y=y_col, ax=ax) if selected_graph == "Line Plot" else \
                        sns.barplot(data=df, x=x_col, y=y_col, ax=ax)
                    ax.set_title(f"{selected_graph}: {x_col} vs {y_col}", fontsize=14, pad=20)
                    st.pyplot(fig)
                    st.success("Plot generated successfully!")

    elif selected_graph in ["Histogram", "KDE Plot"]:
        x_col = st.selectbox("Select Column (Numeric)", numeric_cols)
        if st.button("Generate Graph"):
            with st.spinner("Generating plot..."):
                fig, ax = plt.subplots(figsize=(fig_width, fig_height))
                sns.set_palette(palette)
                sns.histplot(data=df, x=x_col, kde=True, ax=ax) if selected_graph == "Histogram" else \
                sns.kdeplot(data=df, x=x_col, ax=ax)
                ax.set_title(f"{selected_graph}: {x_col}", fontsize=14, pad=20)
                st.pyplot(fig)
                st.success("Plot generated successfully!")

    elif selected_graph in ["Box Plot", "Violin Plot"]:
        col1, col2 = st.columns(2)
        with col1:
            x_col = st.selectbox("Select X-axis Column (Categorical)", ['Species'])
        with col2:
            y_col = st.selectbox("Select Y-axis Column (Numeric)", numeric_cols)
        if st.button("Generate Graph"):
            with st.spinner("Generating plot..."):
                fig, ax = plt.subplots(figsize=(fig_width, fig_height))
                sns.set_palette(palette)
                sns.boxplot(data=df, x=x_col, y=y_col, ax=ax) if selected_graph == "Box Plot" else \
                sns.violinplot(data=df, x=x_col, y=y_col, ax=ax)
                ax.set_title(f"{selected_graph}: {y_col} by {x_col}", fontsize=14, pad=20)
                st.pyplot(fig)
                st.success("Plot generated successfully!")

    elif selected_graph == "Count Plot":
        x_col = st.selectbox("Select Column (Categorical)", ['Species'])
        if st.button("Generate Graph"):
            with st.spinner("Generating plot..."):
                fig, ax = plt.subplots(figsize=(fig_width, fig_height))
                sns.set_palette(palette)
                sns.countplot(data=df, x=x_col, ax=ax)
                ax.set_title(f"Count Plot: {x_col}", fontsize=14, pad=20)
                st.pyplot(fig)
                st.success("Plot generated successfully!")

    elif selected_graph == "Pair Plot":
        if st.button("Generate Graph"):
            with st.spinner("Generating plot..."):
                sns.set_palette(palette)
                fig = sns.pairplot(df, hue='Species')
                st.pyplot(fig)
                st.success("Plot generated successfully!")

    elif selected_graph == "Correlation Heatmap":
        if st.button("Generate Graph"):
            with st.spinner("Generating plot..."):
                corr = df[numeric_cols].corr()
                fig, ax = plt.subplots(figsize=(fig_width, fig_height))
                sns.set_palette(palette)
                sns.heatmap(corr, annot=True, cmap=palette, ax=ax)
                ax.set_title("Correlation Heatmap", fontsize=14, pad=20)
                st.pyplot(fig)
                st.success("Plot generated successfully!")

# Prediction Page
elif page == "Prediction":
    st.title("Prediction Page")
    st.markdown(f"**Model Accuracy:** {accuracy * 100:.2f}%")
    st.markdown("Predict Iris species by entering measurements in the chat bar. Example: `5.1, 3.5, 1.4, 0.2`.")

    # Chat interface
    st.subheader("Chat with the Prediction Bot")
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(f"**{message['timestamp']}** | {message['content']}")

    if prompt := st.chat_input("Enter measurements (sepal_length, sepal_width, petal_length, petal_width)"):
        timestamp = datetime.now().strftime("%H:%M:%S")
        st.session_state.messages.append({"role": "user", "content": prompt, "timestamp": timestamp})
        with st.chat_message("user"):
            st.markdown(f"**{timestamp}** | {prompt}")

        try:
            values = [float(x.strip()) for x in prompt.split(',') if x.strip()]
            if len(values) != 4:
                raise ValueError("Need exactly 4 values.")
            prediction = model.predict([values])[0]
            probabilities = model.predict_proba([values])[0]
            prob_text = ", ".join([f"{cls}: {prob*100:.2f}%" for cls, prob in zip(model.classes_, probabilities)])
            response = f"Predicted species: **{prediction}**<br>Confidence: {prob_text}"
            st.session_state.messages.append({"role": "assistant", "content": response, "timestamp": datetime.now().strftime("%H:%M:%S")})
            with st.chat_message("assistant"):
                st.markdown(f"**{datetime.now().strftime('%H:%M:%S')}** | {response}", unsafe_allow_html=True)
            st.success("Prediction successful!")
        except ValueError as e:
            response = f"Invalid input: {str(e)}. Please enter 4 numbers separated by commas."
            st.session_state.messages.append({"role": "assistant", "content": response, "timestamp": datetime.now().strftime("%H:%M:%S")})
            with st.chat_message("assistant"):
                st.markdown(f"**{datetime.now().strftime('%H:%M:%S')}** | {response}")
            st.error("Prediction failed. Check your input.")
