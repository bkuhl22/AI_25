import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import numpy as np

# Load the data
df = pd.read_csv('watson_stats.csv')

# Create features from recent performance
df['Avg_Targets_Last3'] = df['Targets'].rolling(window=3, min_periods=1).mean()
df['Avg_Rec_Last3'] = df['Receptions'].rolling(window=3, min_periods=1).mean()
df['Avg_Yards_Last3'] = df['Yards'].rolling(window=3, min_periods=1).mean()

# Convert Home/Away to numeric (1 = Home, 0 = Away)
df['Is_Home'] = (df['Home_Away'] == 'Home').astype(int)

# Create features (X) and targets (y) for each stat
# We'll predict Receptions, Yards, and TDs separately
features = ['Avg_Targets_Last3', 'Avg_Rec_Last3', 'Avg_Yards_Last3', 'Is_Home']
X = df[features].fillna(0)  # Fill NaN values with 0 for first few games

# Train models for each stat
print("Training models on Christian Watson's data...")
print(f"Total games: {len(df)}\n")

# Model for Receptions
y_rec = df['Receptions']
X_train, X_test, y_train, y_test = train_test_split(X, y_rec, test_size=0.2, random_state=42)
model_rec = LinearRegression()
model_rec.fit(X_train, y_train)

# Model for Yards
y_yards = df['Yards']
X_train, X_test, y_train, y_test = train_test_split(X, y_yards, test_size=0.2, random_state=42)
model_yards = LinearRegression()
model_yards.fit(X_train, y_train)

# Model for TDs
y_td = df['TD']
X_train, X_test, y_train, y_test = train_test_split(X, y_td, test_size=0.2, random_state=42)
model_td = LinearRegression()
model_td.fit(X_train, y_train)

print("✓ Models trained successfully!\n")

# Get recent stats for prediction (last 3 games)
recent_targets = df['Targets'].tail(3).mean()
recent_rec = df['Receptions'].tail(3).mean()
recent_yards = df['Yards'].tail(3).mean()

# Predict for next game
print("=" * 50)
print("NEXT GAME PREDICTION FOR CHRISTIAN WATSON")
print("=" * 50)

# You can change is_home to 1 (Home) or 0 (Away) for the next game
is_home = 1  # Change this based on next game location

next_game = np.array([[recent_targets, recent_rec, recent_yards, is_home]])

pred_rec = model_rec.predict(next_game)[0]
pred_yards = model_yards.predict(next_game)[0]
pred_td = model_td.predict(next_game)[0]

location = "Home" if is_home else "Away"
print(f"\nGame Location: {location}")
print(f"\nBased on last 3 games average:")
print(f"  Targets: {recent_targets:.1f}")
print(f"  Receptions: {recent_rec:.1f}")
print(f"  Yards: {recent_yards:.1f}")

print(f"\n📊 PREDICTED STAT LINE:")
print(f"  Receptions: {max(0, pred_rec):.1f}")
print(f"  Yards: {max(0, pred_yards):.1f}")
print(f"  Touchdowns: {max(0, pred_td):.1f}")
print("=" * 50)

# Show actual performance trend
print("\n📈 Recent Performance (Last 5 Games):")
recent_5 = df.tail(5)[['Week', 'Opponent', 'Receptions', 'Yards', 'TD']]
print(recent_5.to_string(index=False))
print("=" * 50)