import requests
import pandas as pd
from datetime import datetime
import time
from dotenv import load_dotenv
import os

load_dotenv()

NEWSAPI_KEY = os.getenv("NEWSAPI_KEY")

COINS = ["bitcoin", "ethereum", "tether", "binancecoin", "solana", 
         "xrp", "dogecoin", "cardano", "tron", "avalanche-2"]

def fetch_coingecko_prices():
    print("📊 Fetching prices from CoinGecko...")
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
        print(f"❌ Error fetching CoinGecko data: {response.status_code}")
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
            "price_change_24h": coin["price_change_percentage_24h"],
            "price_change_7d": coin.get("price_change_percentage_7d_in_currency", 0),
            "market_cap_rank": coin["market_cap_rank"]
        })
    
    df = pd.DataFrame(prices_list)
    print(f"✅ Fetched prices for {len(df)} coins")
    return df

def fetch_fear_greed_index():
    print("😨 Fetching Fear & Greed Index...")
    url = "https://api.alternative.me/fng/"
    params = {"limit": 30}
    response = requests.get(url, params=params)
    if response.status_code != 200:
        print(f"❌ Error fetching Fear & Greed data: {response.status_code}")
        return None
    data = response.json()
    fng_list = []
    for item in data["data"]:
        fng_list.append({
            "timestamp": datetime.fromtimestamp(int(item["timestamp"])),
            "fng_value": int(item["value"]),
            "fng_classification": item["value_classification"]
        })
    
    df = pd.DataFrame(fng_list)
    print(f"✅ Fetched {len(df)} days of Fear & Greed data")
    today = df.iloc[0]
    print(f"   Today's Index: {today['fng_value']} ({today['fng_classification']})")
    return df

def fetch_crypto_news():
    print("📰 Fetching news from NewsAPI...")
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
        print(f"❌ Error fetching NewsAPI data: {response.status_code}")
        print(f"   Response: {response.text}")
        return None
    data = response.json()
    if data.get("status") != "ok":
        print(f"❌ NewsAPI error: {data.get('message', 'Unknown error')}")
        return None
    news_list = []
    for item in data.get("articles", []):
        news_list.append({
            "title": item.get("title", ""),
            "description": item.get("description", ""),
            "published_at": item.get("publishedAt", ""),
            "source": item.get("source", {}).get("name", "Unknown"),
            "url": item.get("url", "")
        })
    
    df = pd.DataFrame(news_list)
    print(f"✅ Fetched {len(df)} news articles")
    return df

def calculate_news_sentiment(news_df):
    print("🧮 Calculating news sentiment...")
    if news_df is None or len(news_df) == 0:
        print("   No news data to analyze")
        return None, None
    
    positive_words = [
        "surge", "jump", "gain", "rise", "bull", "bullish", "soar", "rally",
        "high", "record", "boom", "profit", "growth", "up", "positive",
        "adoption", "support", "breakthrough", "success", "milestone"
    ]
    
    negative_words = [
        "crash", "drop", "fall", "bear", "bearish", "plunge", "sink", "low",
        "fear", "panic", "sell", "loss", "decline", "down", "negative",
        "ban", "hack", "scam", "fraud", "warning", "risk", "trouble"
    ]
    
    def score_text(text):
        if not text:
            return 0
        text = text.lower()
        pos_count = sum(1 for word in positive_words if word in text)
        neg_count = sum(1 for word in negative_words if word in text)
        total = pos_count + neg_count
        if total == 0:
            return 0
        return (pos_count - neg_count) / total
    
    news_df["sentiment_score"] = news_df.apply(
        lambda row: score_text(str(row["title"]) + " " + str(row.get("description", ""))),
        axis=1
    )
    
    sentiment_summary = {
        "total_articles": len(news_df),
        "avg_sentiment": news_df["sentiment_score"].mean(),
        "positive_articles": len(news_df[news_df["sentiment_score"] > 0.1]),
        "negative_articles": len(news_df[news_df["sentiment_score"] < -0.1]),
        "neutral_articles": len(news_df[abs(news_df["sentiment_score"]) <= 0.1]),
        "total_positive_votes": news_df[news_df["sentiment_score"] > 0].shape[0],
        "total_negative_votes": news_df[news_df["sentiment_score"] < 0].shape[0]
    }
    
    print(f"   Average Sentiment: {sentiment_summary['avg_sentiment']:.3f}")
    print(f"   Positive/Negative/Neutral: {sentiment_summary['positive_articles']}/{sentiment_summary['negative_articles']}/{sentiment_summary['neutral_articles']}")
    
    return sentiment_summary, news_df

def combine_all_data(prices_df, fng_df, news_df, sentiment_summary):
    print("🔗 Combining all data...")
    today_fng = fng_df.iloc[0]["fng_value"] if fng_df is not None else 50
    avg_price_change_24h = prices_df["price_change_24h"].mean()
    avg_price_change_7d = prices_df["price_change_7d"].mean()
    total_volume = prices_df["total_volume"].sum()
    gainers = len(prices_df[prices_df["price_change_24h"] > 0])
    losers = len(prices_df[prices_df["price_change_24h"] < 0])
    
    snapshot = {
        "timestamp": datetime.now().isoformat(),
        "avg_price_change_24h": avg_price_change_24h,
        "avg_price_change_7d": avg_price_change_7d,
        "total_volume_usd": total_volume,
        "gainers_count": gainers,
        "losers_count": losers,
        "fear_greed_value": today_fng,
        "news_sentiment_avg": sentiment_summary["avg_sentiment"] if sentiment_summary else 0,
        "news_positive_count": sentiment_summary["positive_articles"] if sentiment_summary else 0,
        "news_negative_count": sentiment_summary["negative_articles"] if sentiment_summary else 0,
        "news_total_count": sentiment_summary["total_articles"] if sentiment_summary else 0,
        "btc_price_change_24h": prices_df[prices_df["coin_id"] == "bitcoin"]["price_change_24h"].values[0] if "bitcoin" in prices_df["coin_id"].values else 0,
        "eth_price_change_24h": prices_df[prices_df["coin_id"] == "ethereum"]["price_change_24h"].values[0] if "ethereum" in prices_df["coin_id"].values else 0,
    }
    
    print("✅ Created market snapshot")
    return snapshot

def save_data(prices_df, fng_df, news_df, snapshot):
    print("💾 Saving data to CSV files...")
    import os
    os.makedirs("data", exist_ok=True)
    prices_df.to_csv("data/data_prices.csv", index=False)
    print("   Saved: data/data_prices.csv")
    if fng_df is not None:
        fng_df.to_csv("data/data_fear_greed.csv", index=False)
        print("   Saved: data/data_fear_greed.csv")
    if news_df is not None:
        news_df.to_csv("data/data_news.csv", index=False)
        print("   Saved: data/data_news.csv")
    snapshot_df = pd.DataFrame([snapshot])
    snapshot_df.to_csv("data/data_snapshot.csv", index=False)
    print("   Saved: data/data_snapshot.csv")
    print("✅ All data saved!")

if __name__ == "__main__":
    print("=" * 50)
    print("🚀 CRYPTO SENTIMENT DATA COLLECTION")
    print("=" * 50)
    print()
    prices_df = fetch_coingecko_prices()
    if prices_df is None:
        print("❌ Failed to fetch prices. Exiting.")
        exit(1)
    print()
    time.sleep(1)
    fng_df = fetch_fear_greed_index()
    print()
    time.sleep(1)
    news_df = fetch_crypto_news()
    print()
    sentiment_summary, news_df = calculate_news_sentiment(news_df) if news_df is not None else (None, None)
    print()
    snapshot = combine_all_data(prices_df, fng_df, news_df, sentiment_summary)
    print()
    save_data(prices_df, fng_df, news_df, snapshot)
    print()
    print("=" * 50)
    print("✅ DATA COLLECTION COMPLETE!")
    print("=" * 50)
    print("\n📋 SUMMARY:")
    print(f"   Fear & Greed Index: {snapshot['fear_greed_value']}")
    print(f"   Avg 24h Change: {snapshot['avg_price_change_24h']:.2f}%")
    print(f"   Market: {snapshot['gainers_count']} gainers, {snapshot['losers_count']} losers")
    print(f"   News Sentiment: {snapshot['news_sentiment_avg']:.3f}")
