import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import StandardScaler
import pickle
import os

INPUT_DIM = 12
HIDDEN_DIM =32
LATENT_DIM = 4
LEARNING_RATE = 0.001
EPOCHS = 100

torch.manual_seed(42)
np.random.seed(42)

def load_data():
    snapshot_df = pd.read_csv('data/data_snapshot.csv')
    prices_df = pd.read_csv('data/data_prices.csv')
    fng_df = pd.read_csv('data/data_fear_greed.csv')
    return snapshot_df, prices_df, fng_df

def prepare_features(snapshot_df, prices_df, fng_df):
    snapshot = snapshot_df.iloc[0]
    price_volatility = prices_df["price_change_24h"].std()
    volume_normalized = np.log10(prices_df["total_volume"].mean()+1)
    fng_today = fng_df.iloc[0]["fng_value"] if len(fng_df) > 0 else 50
    fng_today = fng_df.iloc[0]["fng_value"] if len(fng_df) > 0 else 50
    fng_yesterday = fng_df.iloc[1]["fng_value"] if len(fng_df) > 1 else fng_today
    fng_week_ago = fng_df.iloc[6]["fng_value"] if len(fng_df) > 6 else fng_today
    fng_trend_1d = fng_today - fng_yesterday
    fng_trend_7d = fng_today - fng_week_ago
    
    features = {
        "avg_price_change_24h": snapshot["avg_price_change_24h"],
        "avg_price_change_7d": snapshot["avg_price_change_7d"],
        "btc_price_change": snapshot["btc_price_change_24h"],
        "eth_price_change": snapshot["eth_price_change_24h"],
        "price_volatility": price_volatility,
        "volume_log": volume_normalized,
        "fear_greed": fng_today,
        "fng_trend_1d": fng_trend_1d,
        "fng_trend_7d": fng_trend_7d,
        "news_sentiment": snapshot["news_sentiment_avg"],
        "news_positive_ratio": snapshot["news_positive_count"] / (snapshot["news_total_count"] + 1),
        "gainers_ratio": snapshot["gainers_count"] / (snapshot["gainers_count"] + snapshot["losers_count"] + 1)
    }
    
    for name, value in features.items():
        print(f"{name}: {value:.4f}")
        
    return features

def create_training_data(features):
    feature_values = np.array(list(features.values())).reshape(1, -1)
    n_samples = 500
    noise = np.random.randn(n_samples, len(features)) * 0.5
    synthetic_data = feature_values +noise * np.abs(feature_values + 0.1)
    
    fear_scenario = feature_values.copy()
    fear_scenario[0, 6] = 10  
    fear_scenario[0, 0] = -15 
    greed_scenario = feature_values.copy()
    greed_scenario[0, 6] = 90
    greed_scenario[0, 0] = 15
    
    synthetic_data = np.vstack([
        synthetic_data,
        fear_scenario + np.random.randn(50, len(features)) * 0.3,
        greed_scenario + np.random.randn(50, len(features)) * 0.3
    ])
    return synthetic_data

def normalize_data(data):
    scaler = StandardScaler()
    normalized_data = scaler.fit_transform(data)
    return normalized_data, scaler

class SimpleVAE(nn.Module):
    def __init__(self, input_dim, hidden_dim, latent_dim):
        super(SimpleVAE, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )
    
    def encode(self, x):
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar
        
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z):
        return self.decoder(z)
    
    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        reconstructed = self.decode(z)
        return reconstructed, mu, logvar
    
    def get_latent(self, x):
        mu, _ = self.encode(x)
        return mu
    
def vae_loss(reconstructed, original, mu, logvar):
    recon_loss = nn.MSELoss(reduction='sum')(reconstructed, original)
    
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    
    return recon_loss + kl_loss

def train_vae(model, data, epochs=EPOCHS, learning_rate=LEARNING_RATE):
    data_tesor = torch.FloatTensor(data)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    losses = []

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        reconstructed, mu, logvar = model(data_tesor)
        loss = vae_loss(reconstructed, data_tesor, mu, logvar)
        loss.backward()
        optimizer.step()
        avg_loss = loss.item() / len(data)
        losses.append(loss.item())
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch+1}/{epochs}], Loss: {avg_loss:.4f}")
    return losses

def interpret_latent(model, features, scaler):
    features_values = np.array(list(features.values())).reshape(1, -1)
    normalized = scaler.transform(features_values)
    tensor = torch.FloatTensor(normalized)
    model.eval()
    with torch.no_grad():
        latent = model.get_latent(tensor)
    latent_values = latent.numpy()[0]
    
    interpretations = {
        "market_momentum": latent_values[0],
        "sentiment_state": latent_values[1],
        "volatility_regime" : latent_values[2],
        "divergence_signal": latent_values[3]
    }
    for name, value in interpretations.items():
        # Convert to a simple description
        if value > 0.5:
            state = "HIGH"
        elif value < -0.5:
            state = "LOW"
        else:
            state = "NEUTRAL"
        print(f"      {name}: {value:.3f} ({state})")
    
    return interpretations
def save_model(model, scaler, features):
    print("💾 Saving model and artifacts...")
    os.makedirs("models", exist_ok=True)
    torch.save(model.state_dict(), "models/vae_model.pth")
    print("   Saved: models/vae_model.pth")
    
    with open("models/scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    print("   Saved: models/scaler.pkl")
    
    with open("models/feature_names.pkl", "wb") as f:
        pickle.dump(list(features.keys()), f)
    print("   Saved: models/feature_names.pkl")
    
    config = {
        "input_dim": INPUT_DIM,
        "hidden_dim": HIDDEN_DIM,
        "latent_dim": LATENT_DIM
    }
    with open("models/model_config.pkl", "wb") as f:
        pickle.dump(config, f)
    print("   Saved: models/model_config.pkl")
    
    print("All artifacts saved!")
    
if __name__ == "__main__":
    print("=" * 50)
    print("🧠 VAE TRAINING")
    print("=" * 50)
    print()
    
    if not os.path.exists("data/data_snapshot.csv"):
        print("❌ Data files not found!")
        print("   Run data_collection.py first.")
        exit(1)
    
    # Step 1: Load data
    snapshot_df, prices_df, fng_df = load_data()
    print()
    
    # Step 2: Prepare features
    features = prepare_features(snapshot_df, prices_df, fng_df)
    print()
    
    # Step 3: Create training data
    training_data = create_training_data(features)
    print()
    
    # Step 4: Normalize
    normalized_data, scaler = normalize_data(training_data)
    print()
    
    # Step 5: Create VAE model
    model = SimpleVAE(INPUT_DIM, HIDDEN_DIM, LATENT_DIM)
    print(f"   Architecture: {INPUT_DIM} → {HIDDEN_DIM} → {LATENT_DIM} → {HIDDEN_DIM} → {INPUT_DIM}")
    print()
    
    # Step 6: Train
    losses = train_vae(model, normalized_data)
    print()
    
    # Step 7: Interpret
    latent_interpretation = interpret_latent(model, features, scaler)
    print()
    
    # Step 8: Save
    save_model(model, scaler, features)
    print()
    
    print("=" * 50)
    print("✅ VAE TRAINING COMPLETE!")
    print("=" * 50)