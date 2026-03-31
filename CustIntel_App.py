# ================================
# 🔹 IMPORTS
# ================================
import streamlit as st
import pandas as pd
from sqlalchemy import create_engine, text
from google import genai
import time
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import joblib
import torch

# ================================
# 🔹 CONFIG
# ================================
st.set_page_config(page_title="Olist Dashboard", layout="wide")

API_KEY = "AIzaSyCggyTwCj-o6l3fHPdjT6h-QmIu7m-S29Y"
LLM_MODEL = "gemini-3-flash-preview"

client = genai.Client(api_key=API_KEY)

engine = create_engine(
    "mysql+pymysql://root:Temp4now@localhost:3306/custintel_final_project"
)

# ================================
# 🔹 SESSION STATE (PAGE NAV)
# ================================
if "page" not in st.session_state:
    st.session_state.page = "home"

# ================================
# 🔹 UTIL FUNCTIONS
# ================================
def run_sql(query):
    try:
        with engine.connect() as conn:
            return pd.read_sql(text(query), conn)
    except Exception as e:
        return str(e)

def clean_sql(q):
    return q.replace("```sql", "").replace("```", "").strip()

def safe_genai_call(prompt, retries=3):
    for i in range(retries):
        try:
            res = client.models.generate_content(
                model=LLM_MODEL,
                contents=[prompt]
            )
            return res.text
        except Exception as e:
            time.sleep(2)
    return "⚠️ Model error"

def nl_to_sql(q):
    prompt = f"""
Convert to SQL.

Table: reviews_data
Columns:
review_score, review_english, product_category_name,
order_status, customer_city, sentiment_label

Rules:
LIMIT 100
Only SQL

Question:
{q}
"""
    return clean_sql(safe_genai_call(prompt))

def generate_answer(q, df):
    prompt = f"""
Answer using ONLY data:

{df.head(20).to_string()}

Question:
{q}
"""
    return safe_genai_call(prompt)

# ================================
# 🔹 HOME PAGE
# ================================
if st.session_state.page == "home":

    st.title("🛍️ Olist Customer Intelligence Dashboard")

    st.markdown("### Navigate:")

    col1, col2, col3, col4 = st.columns(4)

    if col1.button("📊 EDA"):
        st.session_state.page = "eda"

    if col2.button("🤖 ML"):
        st.session_state.page = "ml"

    if col3.button("🧠 DL"):
        st.session_state.page = "dl"

    if col4.button("💬 Chatbot"):
        st.session_state.page = "chatbot"

# ================================
# 🔹 EDA PAGE
# ================================
elif st.session_state.page == "eda":

    st.title("📊 Exploratory Data Analysis")

    if st.button("⬅ Back"):
        st.session_state.page = "home"


    sns.set_style("whitegrid")

    # =========================
    # 🔹 ROW 1
    # =========================
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("💰 Payment Value Distribution")
        fig, ax = plt.subplots()
        sns.histplot(fact_orders['payment_value'], bins=50, kde=True, color="#4CAF50", ax=ax)
        ax.set_title("Payment Value Distribution")
        st.pyplot(fig)

    with col2:
        st.subheader("📊 Log Payment Distribution")
        fig, ax = plt.subplots()
        sns.histplot(np.log1p(fact_orders['payment_value']), bins=50, kde=True, color="#2196F3", ax=ax)
        ax.set_title("Log Transformed Payment")
        st.pyplot(fig)

    # =========================
    # 🔹 ROW 2
    # =========================
    col1, col2 = st.columns(2)

    orders_per_customer = fact_orders.groupby('customer_unique_id')['order_id'].nunique()

    with col1:
        st.subheader("🛒 Orders per Customer")
        fig, ax = plt.subplots()
        sns.histplot(orders_per_customer, bins=30, color="#FF9800", ax=ax)
        ax.set_title("Orders per Customer")
        st.pyplot(fig)

    avg_payment_by_review = fact_orders.groupby('review_score')['payment_value'].mean().reset_index()

    with col2:
        st.subheader("⭐ Avg Payment vs Review")
        fig, ax = plt.subplots()
        sns.barplot(x='review_score', y='payment_value', data=avg_payment_by_review,
                    palette="viridis", ax=ax)
        ax.set_title("Avg Payment vs Review Score")
        st.pyplot(fig)

    # =========================
    # 🔹 ROW 3
    # =========================
    col1, col2 = st.columns(2)

    fact_orders['order_month_year'] = fact_orders['order_month']
    monthly_revenue = fact_orders.groupby('order_month_year')['payment_value'].sum().reset_index()

    with col1:
        st.subheader("📈 Monthly Revenue Trend")
        fig, ax = plt.subplots()
        sns.lineplot(x='order_month_year', y='payment_value',
                     data=monthly_revenue, marker='o', color="#9C27B0", ax=ax)
        plt.xticks(rotation=45)
        st.pyplot(fig)

    with col2:
        st.subheader("📦 Payment by Review Score")
        fig, ax = plt.subplots()
        sns.boxplot(x='review_score', y='payment_value',
                    data=fact_orders, palette="coolwarm", ax=ax)
        st.pyplot(fig)

    # =========================
    # 🔹 ROW 4
    # =========================
    col1, col2 = st.columns(2)

    # Recency
    today = fact_orders['order_purchase_timestamp'].max() + pd.Timedelta(days=1)
    recency = fact_orders.groupby('customer_unique_id')['order_purchase_timestamp'].max().reset_index()
    recency['recency_days'] = (today - recency['order_purchase_timestamp']).dt.days

    with col1:
        st.subheader("⏳ Customer Recency")
        fig, ax = plt.subplots()
        sns.histplot(recency['recency_days'], bins=30, kde=True, color="#E91E63", ax=ax)
        st.pyplot(fig)

    # RFM
    rfm = fact_orders.groupby('customer_unique_id').agg({
        'order_id': 'nunique',
        'payment_value': 'sum'
    }).reset_index()

    rfm.rename(columns={'order_id': 'frequency', 'payment_value': 'monetary'}, inplace=True)

    with col2:
        st.subheader("💎 Frequency vs Monetary")
        fig, ax = plt.subplots()
        sns.scatterplot(x='frequency', y='monetary', data=rfm,
                        color="#009688", ax=ax)
        st.pyplot(fig)

    # =========================
    # 🔹 ROW 5
    # =========================
    st.subheader("🔗 Correlation Matrix")

    corr_cols = ['payment_value', 'freight_value', 'review_score']
    corr_matrix = fact_orders[corr_cols].corr()

    fig, ax = plt.subplots()
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', ax=ax)
    st.pyplot(fig)
# ================================
# 🔹 ML PAGE
# ================================

# ================================
# 🔹 ML PAGE
# ================================
elif st.session_state.page == "ml":

    st.title("🤖 ML Dashboard")
    if st.button("⬅ Back"):
        st.session_state.page = "home"

    st.subheader("📈 LTV Prediction")
    
    # -----------------------------
    # 1️⃣ Load saved LTV model
    # -----------------------------
    import joblib
    ltv_model = joblib.load("ltv_model.pkl")  # Your saved OLS model
    
    # Optionally, if you used log transform:
    # You can reverse log with np.expm1 when displaying
    
    # -----------------------------
    # 2️⃣ Customer selection
    # -----------------------------
    all_customers = fact_orders['customer_unique_id'].unique()
    selected_customers = st.multiselect("Select Customers for LTV & Churn Prediction", all_customers)

    if selected_customers:
        # Filter feature dataframe for selected customers
        X_ltv_sel = X_ltv.loc[selected_customers]  # X_ltv: features used for LTV model
        X_churn_sel = X_churn.loc[selected_customers]  # X_churn: features for churn model

        # -----------------------------
        # 3️⃣ Make predictions
        # -----------------------------
        # LTV Prediction
        y_ltv_pred = ltv_model.predict(sm.add_constant(X_ltv_sel))
        ltv_df = pd.DataFrame({
            "Customer": selected_customers,
            "LTV": np.expm1(y_ltv_pred.round(2))  # reverse log if log transform applied
        })
        st.dataframe(ltv_df)

        # Churn Prediction
        churn_model = joblib.load("churn_model.pkl")  # Your saved RandomForest model
        y_churn_pred = churn_model.predict(X_churn_sel)
        churn_df = pd.DataFrame({
            "Customer": selected_customers,
            "Churn": ["Yes" if x==1 else "No" for x in y_churn_pred]
        })
        st.subheader("🔮 Churn Prediction")
        st.dataframe(churn_df)

    else:
        st.info("Please select at least one customer to see predictions.")

# ================================
# 🔹 DL PAGE
# ================================

elif st.session_state.page == "dl":

    st.title("🧠 Deep Learning: Next Product Category Prediction")

    if st.button("⬅ Back"):
        st.session_state.page = "home"


    # -----------------------------
    # 1️⃣ Load DL model
    # -----------------------------
    dl_model = torch.load("dl_model.pt")  # Your saved PyTorch model
    dl_model.eval()  # set to evaluation mode

    # Optional: load any encoder/scaler used
    encoder = joblib.load("dl_encoder.pkl") if "dl_encoder.pkl" in os.listdir() else None
    scaler = joblib.load("dl_scaler.pkl") if "dl_scaler.pkl" in os.listdir() else None

    # -----------------------------
    # 2️⃣ User selection
    # -----------------------------
    all_users = fact_orders['customer_unique_id'].unique()
    selected_users = st.multiselect("Select Users for Next Category Prediction", all_users)

    if selected_users:
        # Filter features for selected users
        X_dl_sel = X_dl.loc[selected_users]  # your DL input features

        # Apply encoder/scaler if used
        if encoder:
            X_dl_sel = encoder.transform(X_dl_sel)
        if scaler:
            X_dl_sel = scaler.transform(X_dl_sel)

        X_tensor = torch.tensor(X_dl_sel, dtype=torch.float32)

        # -----------------------------
        # 3️⃣ Make predictions
        # -----------------------------
        with torch.no_grad():
            y_dl_pred = dl_model(X_tensor)
            # Assuming multi-class classification with logits
            y_classes = torch.argmax(y_dl_pred, dim=1).numpy()

        # Map numeric classes back to category names if needed
        category_map = {0: "Electronics", 1: "Fashion", 2: "Home", 3: "Toys"}  # example
        next_category = [category_map[c] for c in y_classes]

        dl_df = pd.DataFrame({
            "User": selected_users,
            "Next Category": next_category
        })

        st.dataframe(dl_df)

    else:
        st.info("Please select at least one user to see predictions.")
# ================================
# 🔹 CHATBOT PAGE
# ================================
elif st.session_state.page == "chatbot":

    st.title("💬 Chatbot")

    if st.button("⬅ Back"):
        st.session_state.page = "home"

    question = st.text_input("Ask a question:")

    if question:
        sql = nl_to_sql(question)
        st.code(sql, language="sql")

        df = run_sql(sql)

        if isinstance(df, str):
            st.error(df)
        elif df.empty:
            st.warning("No data")
        else:
            st.dataframe(df)

            ans = generate_answer(question, df)
            st.success(ans)