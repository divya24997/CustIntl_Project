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
import torch.nn as nn
import os
import statsmodels.api as sm

# ================================
# 🔹 CONFIG
# ================================
st.set_page_config(page_title="Olist Dashboard", layout="wide")

st.markdown("""
<style>

/* 🌟 HOME PAGE - Bright Blue FULL SCREEN */
.home-bg {
    background-color: #4A90E2;
}

/* 🔵 OTHER PAGES - Softer Blue FULL SCREEN */
.other-bg {
    background-color: #D6E6FA;
}

/* Apply background to entire app */
.stApp.home {
    background-color: #4A90E2;
}

.stApp.other {
    background-color: #D6E6FA;
}

</style>
""", unsafe_allow_html=True)

# 🔐 Secure API Key

API_KEY = os.getenv("API_KEY")
LLM_MODEL = "gemini-3-flash-preview"

client = genai.Client(api_key=API_KEY)

engine = create_engine(
    "mysql+pymysql://root:Temp4now@localhost:3306/custintel_final_project"
)


def set_bg(color):
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {color};
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

# ================================
# 🔹 UTIL FUNCTIONS
# ================================
def run_sql(query):
    try:
        with engine.connect() as conn:
            return pd.read_sql(text(query), conn)
    except Exception as e:
        return str(e)

def clean_sql(sql):
    return (
        sql.replace("```sql", "")
         .replace("```", "")
         .replace("\n", " ")
         .strip()
    )
#def clean_sql(q):
 #   return q.replace("```sql", "").replace("```", "").strip()

# 🔐 SQL SAFETY
def is_safe_sql(sql):
    forbidden = ["DROP", "DELETE", "UPDATE", "INSERT", "ALTER"]
    return not any(word in sql.upper() for word in forbidden)

def is_valid_sql(sql):
    if not sql:
        return False
    sql_upper = sql.upper()
    return (
        "SELECT" in sql_upper and
        "FROM" in sql_upper and
        "⚠️" not in sql_upper
    )

def extract_text(response):
    try:
        parts = response.candidates[0].content.parts
        return " ".join([p.text for p in parts if hasattr(p, "text")])
    except Exception:
        return None


# ================================
# 🔹 SAFE GENAI CALL (FIXED)
# ================================
def safe_genai_call(prompt, retries=3):
    for _ in range(retries):
        try:
            res = client.models.generate_content(
                model=LLM_MODEL,
                contents=[prompt]
            )

            # ✅ safer extraction (IMPORTANT FIX)
            if res and hasattr(res, "candidates"):
                parts = res.candidates[0].content.parts
                text_output = " ".join(
                    [p.text for p in parts if hasattr(p, "text")]
                )
                return text_output.strip()

            return "⚠️ Empty response"

        except Exception:
            time.sleep(2)

    return "⚠️ Model error"
#def safe_genai_call(prompt, retries=3):
 #   for _ in range(retries):
  #      try:
   #         res = client.models.generate_content(
    #            model=LLM_MODEL,
     #           contents=[prompt]
      #      )
       #     return res.text if res and res.text else "⚠️ Empty response"
        #except Exception:
         #   time.sleep(2)
    #return "⚠️ Model error"


def nl_to_sql(question):
    prompt = f"""
You are a SQL expert.

Table/View: reviews_data (this is a SQL VIEW)

Columns:
review_score, review_english, product_category_name,
order_status, customer_city, sentiment_label

Rules:
- ONLY return SELECT queries
- DO NOT return explanations
- DO NOT return anything except SQL
- Exclude NULL review_english
- Use LIMIT 100

Question:
{question}
"""
    sql = safe_genai_call(prompt)
    return clean_sql(sql)


#def nl_to_sql(q):
 #   prompt = f"""
#You are a SQL expert.

#ONLY return valid MySQL SELECT queries.
#DO NOT use DELETE, UPDATE, DROP, INSERT, ALTER.

#Table: reviews_data
#Columns:
#review_score, review_english, product_category_name,
#order_status, customer_city, sentiment_label

#Limit results to 100 rows.

#Question:
#{q}
#"""
   # return clean_sql(safe_genai_call(prompt))

def generate_answer(q, df):
    prompt = f"""
Answer using ONLY this data:

{df.head(20).to_string()}

Question:
{q}
"""
    return safe_genai_call(prompt)


    
# ================================
# 🔹 LOAD DATA (IMPORTANT)
# ================================
@st.cache_data
def load_data_from_db():

    query = "SELECT * FROM fact_orders"
    fact_orders = run_sql(query)

    if isinstance(fact_orders, str):
        st.error(f"Database error: {fact_orders}")
        st.stop()

    # Ensure datetime
    fact_orders['order_purchase_timestamp'] = pd.to_datetime(
        fact_orders['order_purchase_timestamp']
    )

    # -----------------------------
    # 🔹 CUSTOMER LEVEL FEATURES
    # -----------------------------
    customer_ltv = fact_orders.groupby('customer_unique_id').agg(
        total_spend=('payment_value', 'sum'),
        num_orders=('order_id', 'nunique'),
        first_purchase=('order_purchase_timestamp', 'min'),
        last_purchase=('order_purchase_timestamp', 'max'),
        avg_freight_value=('freight_value', 'mean'),
        avg_review_score=('review_score', 'mean'),
        num_reviews=('review_score', 'count'),
        positive_review_ratio=('review_score', lambda x: (x >= 4).sum() / x.count())
    ).reset_index()

    # -----------------------------
    # 🔹 DERIVED FEATURES
    # -----------------------------
    customer_ltv['avg_purchase_value'] = (
        customer_ltv['total_spend'] / customer_ltv['num_orders']
    )

    customer_ltv['customer_lifespan'] = (
        customer_ltv['last_purchase'] - customer_ltv['first_purchase']
    ).dt.days + 1

    customer_ltv['purchase_frequency'] = (
        customer_ltv['num_orders'] / customer_ltv['customer_lifespan']
    )

    # Recency
    today = fact_orders['order_purchase_timestamp'].max() + pd.Timedelta(days=1)
    customer_ltv['recency'] = (
        today - customer_ltv['last_purchase']
    ).dt.days

    # -----------------------------
    # 🔹 LTV FEATURES
    # -----------------------------
    X_ltv = customer_ltv.set_index('customer_unique_id')[
        ['avg_purchase_value', 'avg_freight_value', 'customer_lifespan']
    ]

    # -----------------------------
    # 🔹 CHURN FEATURES (IMPORTANT)
    # -----------------------------
    churn_features = [
        'num_orders',
        'num_reviews',
        'purchase_frequency',
        'customer_lifespan',
        'avg_purchase_value',
        'avg_freight_value',
        'positive_review_ratio',
        'avg_review_score'
    ]
    
    X_churn = customer_ltv.set_index('customer_unique_id')[churn_features]
    X_churn['orders_times_freq'] = X_churn['num_orders'] * X_churn['purchase_frequency']
    X_churn['reviews_times_freight'] = X_churn['num_reviews'] * X_churn['avg_freight_value']


    query1 = """
    SELECT 
        f.customer_unique_id,
        f.product_id,
        f.order_purchase_timestamp,
        p.product_category_name
    FROM fact_orders f
    JOIN dim_product p
    ON f.product_id = p.product_id
    """

    df_seq = run_sql(query1)

    df_seq['order_purchase_timestamp'] = pd.to_datetime(df_seq['order_purchase_timestamp'])
    df_seq = df_seq.dropna(subset=['product_category_name'])

    df_seq = df_seq.sort_values(['customer_unique_id', 'order_purchase_timestamp'])

    return fact_orders, X_ltv, X_churn, df_seq


fact_orders, X_ltv, X_churn, df_seq = load_data_from_db()





class BehavioralMLP(nn.Module):
    def __init__(self, num_categories, embedding_dim=16):
        super().__init__()
        self.embedding = nn.Embedding(num_categories, embedding_dim)
        
        self.net = nn.Sequential(
            nn.Linear(embedding_dim * 2, 128),
            nn.ReLU(),
            nn.Dropout(0.4),
            
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            
            nn.Linear(64, num_categories)
        )

    def forward(self, x):
        x = self.embedding(x)              # (batch, seq_len, embed_dim)
        x = x.view(x.size(0), -1)          # flatten
        return self.net(x)                 # logits

# ================================
# 🔹 LOAD MODELS (CACHED)
# ================================
@st.cache_resource
def load_models():
    ltv_model = joblib.load("ltv_model.pkl")
    churn_model = joblib.load("churn_rf_model.pkl")
    #dl_model = torch.load("dl_model.pt", map_location="cpu")
    encoder = joblib.load("category_encoder.pkl")
    num_categories = len(encoder.classes_)
    dl_model = torch.load("dl_model.pt", map_location="cpu", weights_only=False)
    #dl_model = BehavioralMLP(num_categories)
    #dl_model.load_state_dict(torch.load("dl_model.pt", map_location="cpu"))
    dl_model.eval()
    
    
    
    return ltv_model, churn_model, dl_model, encoder

ltv_model, churn_model, dl_model, encoder = load_models()

# ================================
# 🔹 SESSION STATE
# ================================
if "page" not in st.session_state:
    st.session_state.page = "home"

page = st.session_state.page

# 🎨 Decide background color
bg_color = "#4A90E2" if page == "home" else "#D6E6FA"

# Apply full-page background
st.markdown(f"""
<style>
.stApp {{
    background-color: {bg_color};
}}
</style>
""", unsafe_allow_html=True)

# ================================
# 🔹 HOME PAGE
# ================================
if st.session_state.page == "home":

    # Spacer (push content down → vertical centering feel)
    st.markdown("<br><br><br>", unsafe_allow_html=True)

    # Center horizontally using columns
    col1, col2, col3 = st.columns([1, 2, 1])

    with col2:

        st.markdown("<h1 style='text-align: center;'>🛍️ Olist Customer Intelligence Dashboard</h1>", unsafe_allow_html=True)

        st.markdown("""
        <p style='text-align: center; font-size:18px;'>
        This dashboard provides end-to-end customer analytics using 
        <b>EDA, Machine Learning, Deep Learning, and Generative AI</b>.
        <br><br>
        </p>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Buttons (centered block)
        if st.button("📊 Explore customer behavior", use_container_width=True):
            st.session_state.page = "eda"

        if st.button("🤖 Predict Lifetime Value & Churn", use_container_width=True):
            st.session_state.page = "ml"

        if st.button("🧠 Forecast next product category", use_container_width=True):
            st.session_state.page = "dl"

        if st.button("💬 Ask questions using AI-powered chatbot", use_container_width=True):
            st.session_state.page = "chatbot"

    # Spacer bottom
    st.markdown("<br><br><br>", unsafe_allow_html=True)

    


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
elif st.session_state.page == "ml":

    
    st.title("🤖 ML Dashboard")

    if st.button("⬅ Back"):
        st.session_state.page = "home"

    all_customers = fact_orders['customer_unique_id'].unique()
    selected_customers = st.multiselect("Select Customers", all_customers)

    if selected_customers:

        valid_customers = [c for c in selected_customers if c in X_ltv.index]

        if not valid_customers:
            st.warning("No valid customers found.")
            st.stop()

        X_ltv_sel = X_ltv.loc[valid_customers]
        X_churn_sel = X_churn.loc[valid_customers]

        # LTV
        y_ltv_pred = ltv_model.predict(sm.add_constant(X_ltv_sel, has_constant='add'))
        ltv_df = pd.DataFrame({
            "Customer": valid_customers,
            "LTV": np.expm1(y_ltv_pred.round(2))
        })

        st.subheader("📈 LTV Prediction")
        st.dataframe(ltv_df)

        
        # ✅ Description
        st.markdown("""
        **What is LTV?**  
        Customer Lifetime Value (LTV) estimates the total revenue a customer is expected to generate over their lifetime.

        **How to use this?**
        - 💎 High LTV → Focus on retention & loyalty programs  
        - ⚠️ Low LTV → Optimize acquisition cost  
        - 🎯 Helps prioritize high-value customers
        """)

        # Churn
        y_churn_pred = churn_model.predict(X_churn_sel)
        churn_df = pd.DataFrame({
            "Customer": valid_customers,
            "Churn": ["Yes" if x == 1 else "No" for x in y_churn_pred]
        })

        st.subheader("🔮 Churn Prediction")
        st.dataframe(churn_df)

        # ✅ Description
        st.markdown("""
        **What is Churn?**  
        Churn prediction identifies customers who are likely to stop purchasing.

        **How to use this?**
        - 🚨 "Yes" → Target with retention campaigns  
        - 🎁 Offer discounts, incentives, or engagement strategies  
        - 📉 Reduces customer loss and improves revenue stability
        """)

    

# ================================
# 🔹 DL PAGE
# ================================

SEQUENCE_LENGTH = 2

def get_last_sequence(df, user_id, encoder):
    user_data = df[df['customer_unique_id'] == user_id]

    if user_data.empty:
        return None

    try:
        categories = encoder.transform(user_data['product_category_name'])
    except Exception as e:
        print(f"Encoding error for user {user_id}: {e}")
        return None

    if len(categories) < SEQUENCE_LENGTH:
        return None

    return categories[-SEQUENCE_LENGTH:]


# This must be part of the main page logic, not standalone
if st.session_state.page == "dl":

    
    st.title("🧠 Next Category Prediction")

    if st.button("⬅ Back"):
        st.session_state.page = "home"

    all_users = df_seq['customer_unique_id'].unique()
    selected_users = st.multiselect("Select Users", all_users)

    results = []

    if selected_users:

        for user in selected_users:

            seq = get_last_sequence(df_seq, user, encoder)

            if seq is None:
                results.append((user, "Not enough data", 0))
                continue

            X_tensor = torch.tensor([seq], dtype=torch.long)

            with torch.no_grad():
                outputs = dl_model(X_tensor)
                probs = torch.softmax(outputs, dim=1)

                pred_class = torch.argmax(probs, dim=1).item()
                confidence = probs.max().item()

            category = encoder.inverse_transform([pred_class])[0]

            results.append((user, category, round(confidence, 3)))

        dl_df = pd.DataFrame(results, columns=[
            "User", "Next Category", "Confidence"
        ])

        st.dataframe(dl_df)
 
        # ✅ DESCRIPTION
        st.markdown("""
        **What is this prediction?**  
        This deep learning model predicts the **next product category** a customer is likely to purchase based on their recent buying behavior.

        **How does it work?**
        - Uses sequence learning (last 2 purchases → next purchase)
        - Learns patterns in customer behavior using embeddings
        - Captures hidden relationships between product categories

        **How to use this?**
        - 🎯 Recommend relevant products to customers  
        - 🛍️ Improve cross-selling & upselling strategies  
        - 📈 Personalize marketing campaigns  
        - 🚀 Enhance customer experience with better recommendations  

        **Confidence Score**
        - Shows how confident the model is in its prediction  
        - Higher value → more reliable recommendation
        """)

    else:
        st.info("Please select users to see predictions.")

    
# ================================
# 🔹 CHATBOT PAGE
# ================================
elif st.session_state.page == "chatbot":

    
    st.title("💬 Chatbot")

    if st.button("⬅ Back"):
        st.session_state.page = "home"

    question = st.chat_input("Ask a question...")

    if question:

        with st.spinner("Thinking... 🤔"):

            sql = nl_to_sql(question)
            st.code(sql, language="sql")

            # ✅ NEW: validate SQL before running
            if not is_valid_sql(sql):
                st.error("❌ Failed to generate valid SQL. Try rephrasing.")
                st.stop()

            # Optional safety
            if not is_safe_sql(sql):
                st.error("❌ Unsafe query blocked")
                st.stop()

            st.code(sql, language="sql")

            df = run_sql(sql)

            if isinstance(df, str):
                st.error(f"❌ SQL Error: {df}")

            elif df.empty:
                st.warning("⚠️ No data found")

            else:
                st.dataframe(df)

                ans = generate_answer(question, df)
                st.success(ans)
    