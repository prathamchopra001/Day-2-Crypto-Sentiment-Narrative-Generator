"""
Day 2: Crypto Sentiment Narrative Generator
File 3: Streamlit App

This app:
1. Fetches live market data
2. Uses the trained VAE to get latent representation
3. Sends the analysis to Ollama for narrative generation
4. Displays everything in a nice dashboard
"""

import streamlit as st
import pandas as pd
import numpy as np
import torch
import pickle
import requests
from datetime import datetime
import time
from dotenv import load_dotenv
import os   

load_dotenv()

# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Crypto Sentiment Narrator",
    page_icon="📊",
    layout="wide"
)

# ============================================================
# CONFIGURATION
# ============================================================

NEWSAPI_KEY = os.getenv("NEWSAPI_KEY")  # Replace with your key

COINS = ["bitcoin", "ethereum", "tether", "binancecoin", "solana",
         "xrp", "dogecoin", "cardano", "tron", "avalanche-2"]

OLLAMA_MODEL = "llama3.1:8b"
OLLAMA_URL = "http://localhost:11434/api/generate"


# ============================================================
# VAE MODEL (same as training script)
# ============================================================

class SimpleVAE(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim, latent_dim):
        super(SimpleVAE, self).__init__()
        
        self.encoder = torch.nn.Sequential(
            torch.nn.Linear(input_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, hidden_dim),
            torch.nn.ReLU()
        )
        
        self.fc_mu = torch.nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = torch.nn.Linear(hidden_dim, latent_dim)
        
        self.decoder = torch.nn.Sequential(
            torch.nn.Linear(latent_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, input_dim)
        )
    
    def encode(self, x):
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)
    
    def get_latent(self, x):
        mu, _ = self.encode(x)
        return mu


# ============================================================
# DATA FETCHING FUNCTIONS
# ============================================================

@st.cache_data(ttl=300)  # Cache for 5 minutes
def fetch_prices():
    """Fetches current prices from CoinGecko."""
    url = "https://api.coingecko.com/api/v3/coins/markets"
    params = {
        "vs_currency": "usd",
        "ids": ",".join(COINS),
        "order": "market_cap_desc",
        "sparkline": False,
        "price_change_percentage": "24h,7d"
    }
    
    response = requests.get(url, params=params)
    if response.status_code != 200:
        return None
    
    data = response.json()
    prices_list = []
    for coin in data:
        prices_list.append({
            "coin_id": coin["id"],
            "symbol": coin["symbol"].upper(),
            "name": coin["name"],
            "current_price": coin["current_price"],
            "market_cap": coin["market_cap"],
            "total_volume": coin["total_volume"],
            "price_change_24h": coin["price_change_percentage_24h"] or 0,
            "price_change_7d": coin.get("price_change_percentage_7d_in_currency", 0) or 0,
        })
    
    return pd.DataFrame(prices_list)


@st.cache_data(ttl=300)
def fetch_fear_greed():
    """Fetches Fear & Greed Index."""
    url = "https://api.alternative.me/fng/"
    params = {"limit": 30}
    
    response = requests.get(url, params=params)
    if response.status_code != 200:
        return None
    
    data = response.json()
    fng_list = []
    for item in data["data"]:
        fng_list.append({
            "timestamp": datetime.fromtimestamp(int(item["timestamp"])),
            "fng_value": int(item["value"]),
            "fng_classification": item["value_classification"]
        })
    
    return pd.DataFrame(fng_list)


@st.cache_data(ttl=300)
def fetch_news():
    """Fetches news from NewsAPI."""
    url = "https://newsapi.org/v2/everything"
    params = {
        "apiKey": NEWSAPI_KEY,
        "q": "bitcoin OR ethereum OR crypto OR cryptocurrency",
        "language": "en",
        "sortBy": "publishedAt",
        "pageSize": 50
    }
    
    response = requests.get(url, params=params)
    if response.status_code != 200:
        return None
    
    data = response.json()
    if data.get("status") != "ok":
        return None
    
    news_list = []
    for item in data.get("articles", []):
        news_list.append({
            "title": item.get("title", ""),
            "description": item.get("description", ""),
            "published_at": item.get("publishedAt", ""),
            "source": item.get("source", {}).get("name", "Unknown"),
        })
    
    df = pd.DataFrame(news_list)
    
    # Simple keyword-based sentiment
    positive_words = ["surge", "jump", "gain", "rise", "bull", "soar", "rally", "high", "boom", "profit", "up"]
    negative_words = ["crash", "drop", "fall", "bear", "plunge", "sink", "low", "fear", "panic", "loss", "down"]
    
    def score_text(text):
        if not text:
            return 0
        text = text.lower()
        pos = sum(1 for w in positive_words if w in text)
        neg = sum(1 for w in negative_words if w in text)
        total = pos + neg
        return (pos - neg) / total if total > 0 else 0
    
    if len(df) > 0:
        df["sentiment_score"] = df.apply(
            lambda row: score_text(str(row["title"]) + " " + str(row.get("description", ""))),
            axis=1
        )
    
    return df


# ============================================================
# FEATURE PREPARATION
# ============================================================

def prepare_features(prices_df, fng_df, news_df):
    """Prepares features for the VAE."""
    
    # Price metrics
    avg_price_change_24h = prices_df["price_change_24h"].mean()
    avg_price_change_7d = prices_df["price_change_7d"].mean()
    price_volatility = prices_df["price_change_24h"].std()
    volume_normalized = np.log10(prices_df["total_volume"].mean() + 1)
    
    btc_change = prices_df[prices_df["coin_id"] == "bitcoin"]["price_change_24h"].values
    btc_change = btc_change[0] if len(btc_change) > 0 else 0
    
    eth_change = prices_df[prices_df["coin_id"] == "ethereum"]["price_change_24h"].values
    eth_change = eth_change[0] if len(eth_change) > 0 else 0
    
    gainers = len(prices_df[prices_df["price_change_24h"] > 0])
    losers = len(prices_df[prices_df["price_change_24h"] < 0])
    
    # Fear & Greed
    fng_today = fng_df.iloc[0]["fng_value"] if fng_df is not None and len(fng_df) > 0 else 50
    fng_yesterday = fng_df.iloc[1]["fng_value"] if fng_df is not None and len(fng_df) > 1 else fng_today
    fng_week_ago = fng_df.iloc[6]["fng_value"] if fng_df is not None and len(fng_df) > 6 else fng_today
    
    # News sentiment
    news_sentiment = news_df["sentiment_score"].mean() if news_df is not None and len(news_df) > 0 else 0
    positive_news = len(news_df[news_df["sentiment_score"] > 0.1]) if news_df is not None and len(news_df) > 0 else 0
    total_news = len(news_df) if news_df is not None else 1
    
    features = {
        "avg_price_change_24h": avg_price_change_24h,
        "avg_price_change_7d": avg_price_change_7d,
        "btc_price_change": btc_change,
        "eth_price_change": eth_change,
        "price_volatility": price_volatility,
        "volume_log": volume_normalized,
        "fear_greed": fng_today,
        "fng_trend_1d": fng_today - fng_yesterday,
        "fng_trend_7d": fng_today - fng_week_ago,
        "news_sentiment": news_sentiment,
        "news_positive_ratio": positive_news / (total_news + 1),
        "gainers_ratio": gainers / (gainers + losers + 1)
    }
    
    return features


# ============================================================
# VAE INFERENCE
# ============================================================

def load_vae_model():
    """Loads the trained VAE model."""
    try:
        # Load config
        with open("models/model_config.pkl", "rb") as f:
            config = pickle.load(f)
        
        # Create model
        model = SimpleVAE(config["input_dim"], config["hidden_dim"], config["latent_dim"])
        
        # Load weights
        model.load_state_dict(torch.load("models/vae_model.pth", weights_only=True))
        model.eval()
        
        # Load scaler
        with open("models/scaler.pkl", "rb") as f:
            scaler = pickle.load(f)
        
        return model, scaler
    
    except FileNotFoundError:
        return None, None


def get_latent_interpretation(model, scaler, features):
    """Gets latent vector and interprets it."""
    
    # Prepare input
    feature_values = np.array(list(features.values())).reshape(1, -1)
    normalized = scaler.transform(feature_values)
    tensor = torch.FloatTensor(normalized)
    
    # Get latent
    with torch.no_grad():
        latent = model.get_latent(tensor)
    
    latent_values = latent.numpy()[0]
    
    interpretations = {
        "market_momentum": latent_values[0],
        "sentiment_state": latent_values[1],
        "volatility_regime": latent_values[2],
        "divergence_signal": latent_values[3]
    }
    
    return interpretations


# ============================================================
# OLLAMA NARRATIVE GENERATION
# ============================================================

def generate_narrative(features, latent, prices_df, fng_df, news_df):
    """Generates a market narrative using Ollama."""
    
    # Get Fear & Greed classification
    fng_class = fng_df.iloc[0]["fng_classification"] if fng_df is not None and len(fng_df) > 0 else "Neutral"
    fng_value = fng_df.iloc[0]["fng_value"] if fng_df is not None and len(fng_df) > 0 else 50
    
    # Get top gainers and losers
    top_gainer = prices_df.loc[prices_df["price_change_24h"].idxmax()]
    top_loser = prices_df.loc[prices_df["price_change_24h"].idxmin()]
    
    # Get top news headlines
    top_news = ""
    if news_df is not None and len(news_df) > 0:
        for _, row in news_df.head(3).iterrows():
            top_news += f"- {row['title']}\n"
    
    # Build prompt
    prompt = f"""You are a cryptocurrency market analyst. Write a brief market narrative report (3-4 paragraphs) based on this data:

MARKET STATE:
- Fear & Greed Index: {fng_value} ({fng_class})
- Average 24h Price Change: {features['avg_price_change_24h']:.2f}%
- BTC 24h Change: {features['btc_price_change']:.2f}%
- ETH 24h Change: {features['eth_price_change']:.2f}%
- Top Gainer: {top_gainer['name']} ({top_gainer['price_change_24h']:.2f}%)
- Top Loser: {top_loser['name']} ({top_loser['price_change_24h']:.2f}%)

SENTIMENT ANALYSIS:
- Market Momentum Signal: {latent['market_momentum']:.2f} (positive = bullish, negative = bearish)
- Sentiment State: {latent['sentiment_state']:.2f} (positive = greedy, negative = fearful)
- Volatility Regime: {latent['volatility_regime']:.2f} (positive = volatile, negative = calm)
- Price-Sentiment Divergence: {latent['divergence_signal']:.2f} (high = divergence detected)

TOP NEWS:
{top_news}

Write a professional but accessible market narrative. Include:
1. Overall market mood and direction
2. Key movers and why they might be moving
3. Any notable patterns or divergences
4. A brief outlook

Keep it concise and insightful. Don't just repeat the numbers - interpret them."""

    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False
            },
            timeout=60
        )
        
        if response.status_code == 200:
            return response.json()["response"]
        else:
            return f"Error generating narrative: {response.status_code}"
    
    except requests.exceptions.ConnectionError:
        return "⚠️ Could not connect to Ollama. Make sure Ollama is running (`ollama serve`)."
    except Exception as e:
        return f"Error: {str(e)}"


# ============================================================
# STREAMLIT APP
# ============================================================

def main():
    # Top row with title and refresh button
    col_title, col_refresh = st.columns([6, 1])
    
    with col_title:
        st.title("📊 Crypto Sentiment Narrative Generator")
        st.markdown("*Real-time market analysis powered by VAE + LLM*")
    
    with col_refresh:
        st.write("")  # Spacing
        if st.button("🔄 Refresh"):
            st.cache_data.clear()
            st.rerun()
    
    st.divider()
    
    # Main content
    with st.spinner("Fetching market data..."):
        prices_df = fetch_prices()
        fng_df = fetch_fear_greed()
        news_df = fetch_news()
    
    if prices_df is None:
        st.error("❌ Failed to fetch price data from CoinGecko")
        return
    
    # Display metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        fng_value = fng_df.iloc[0]["fng_value"] if fng_df is not None else "N/A"
        fng_class = fng_df.iloc[0]["fng_classification"] if fng_df is not None else "N/A"
        st.metric("Fear & Greed", f"{fng_value}", fng_class)
    
    with col2:
        avg_change = prices_df["price_change_24h"].mean()
        st.metric("Avg 24h Change", f"{avg_change:.2f}%")
    
    with col3:
        btc_price = prices_df[prices_df["coin_id"] == "bitcoin"]["current_price"].values[0]
        btc_change = prices_df[prices_df["coin_id"] == "bitcoin"]["price_change_24h"].values[0]
        st.metric("BTC Price", f"${btc_price:,.0f}", f"{btc_change:.2f}%")
    
    with col4:
        gainers = len(prices_df[prices_df["price_change_24h"] > 0])
        losers = len(prices_df[prices_df["price_change_24h"] < 0])
        st.metric("Gainers/Losers", f"{gainers}/{losers}")
    
    st.divider()
    
    # Prices table
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("💰 Top Cryptocurrencies")
        display_df = prices_df[["symbol", "current_price", "price_change_24h", "price_change_7d"]].copy()
        display_df.columns = ["Symbol", "Price (USD)", "24h %", "7d %"]
        display_df["Price (USD)"] = display_df["Price (USD)"].apply(lambda x: f"${x:,.2f}")
        display_df["24h %"] = display_df["24h %"].apply(lambda x: f"{x:.2f}%")
        display_df["7d %"] = display_df["7d %"].apply(lambda x: f"{x:.2f}%")
        st.dataframe(display_df, use_container_width=True, hide_index=True)
    
    with col2:
        st.subheader("📰 Latest News")
        if news_df is not None and len(news_df) > 0:
            for _, row in news_df.head(5).iterrows():
                sentiment = "🟢" if row["sentiment_score"] > 0.1 else "🔴" if row["sentiment_score"] < -0.1 else "⚪"
                st.markdown(f"{sentiment} **{row['source']}**: {row['title'][:80]}...")
        else:
            st.info("No news available")
    
    st.divider()
    
    # VAE Analysis
    st.subheader("🧠 VAE Market Analysis")
    
    model, scaler = load_vae_model()
    
    if model is None:
        st.warning("⚠️ VAE model not found. Run `02_train_vae.py` first.")
        latent = {
            "market_momentum": 0,
            "sentiment_state": 0,
            "volatility_regime": 0,
            "divergence_signal": 0
        }
    else:
        features = prepare_features(prices_df, fng_df, news_df)
        latent = get_latent_interpretation(model, scaler, features)
        
        # Display latent dimensions
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            momentum = latent["market_momentum"]
            state = "Bullish" if momentum > 0.3 else "Bearish" if momentum < -0.3 else "Neutral"
            st.metric("Market Momentum", f"{momentum:.2f}", state)
        
        with col2:
            sentiment = latent["sentiment_state"]
            state = "Greedy" if sentiment > 0.3 else "Fearful" if sentiment < -0.3 else "Neutral"
            st.metric("Sentiment State", f"{sentiment:.2f}", state)
        
        with col3:
            volatility = latent["volatility_regime"]
            state = "Volatile" if volatility > 0.3 else "Calm" if volatility < -0.3 else "Normal"
            st.metric("Volatility Regime", f"{volatility:.2f}", state)
        
        with col4:
            divergence = latent["divergence_signal"]
            state = "Diverging" if abs(divergence) > 0.5 else "Aligned"
            st.metric("Price-Sentiment", f"{divergence:.2f}", state)
    
    st.divider()
    
    # Narrative Generation
    st.subheader("📝 AI Market Narrative")
    
    if st.button("🤖 Generate Narrative", type="primary"):
        features = prepare_features(prices_df, fng_df, news_df)
        
        with st.spinner("Generating narrative with Ollama..."):
            narrative = generate_narrative(features, latent, prices_df, fng_df, news_df)
        
        st.markdown(narrative)
    else:
        st.info("Click the button above to generate an AI market narrative")
    
    # Footer
    st.divider()
    
    # Data sources
    st.markdown("**Data Sources:**  CoinGecko (Prices) • Alternative.me (Fear & Greed) • NewsAPI (News) • Ollama (Narratives)")
    
    st.caption(f"Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()