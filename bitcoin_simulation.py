import numpy as np
import pandas as pd

def simulate_btc_prices(days=60, start_price=60000, volatility=0.03, seed=None):
    """
    Simulates Bitcoin prices using Geometric Brownian Motion.
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Drift is assumed to be small/neutral for this simulation
    mu = 0.0002 
    dt = 1 
    drift = (mu - 0.5 * volatility**2) * dt
    shock = volatility * np.random.normal(0, 1, days)
    daily_log_returns = drift + shock
    daily_returns = np.exp(daily_log_returns)
    
    price_path = [start_price]
    for ret in daily_returns:
        price_path.append(price_path[-1] * ret)
        
    return price_path

def process_data(prices):
    """
    Creates a DataFrame and calculates moving averages.
    """
    df = pd.DataFrame(prices, columns=['Price'])
    df['Day'] = df.index
    
    # Calculate Moving Averages
    df['MA7'] = df['Price'].rolling(window=7).mean()
    df['MA30'] = df['Price'].rolling(window=30).mean()
    
    return df

def run_strategy(df, initial_cash=10000):
    """
    Runs the Golden Cross trading strategy.
    Returns the updated DataFrame with ledger info.
    """
    cash = initial_cash
    btc = 0.0
    
    # We will store daily states
    ledger = []
    
    for index, row in df.iterrows():
        price = row['Price']
        ma7 = row['MA7']
        ma30 = row['MA30']
        
        action = "Hold"
        
        # Check if MAs are valid (they are NaN for the first few days)
        if not np.isnan(ma7) and not np.isnan(ma30):
            # Golden Cross: MA7 crosses above MA30 -> BUY
            # We check if we are currently in a "Buy" state (MA7 > MA30) and have Cash
            # Strictly speaking, a "Cross" happens when it goes from below to above.
            # But "Golden Cross strategy" often implies "Long when Short > Long".
            # We implement: If Signal is Long (MA7 > MA30) and we don't have BTC, Buy.
            
            if ma7 > ma30:
                if cash > 0:
                    btc = cash / price
                    cash = 0
                    action = "Buy"
            
            # Death Cross: MA7 crosses below MA30 -> SELL
            elif ma7 < ma30:
                if btc > 0:
                    cash = btc * price
                    btc = 0
                    action = "Sell"
        
        total_value = cash + (btc * price)
        
        ledger.append({
            'Day': int(row['Day']),
            'Price': price,
            'MA7': ma7,
            'MA30': ma30,
            'Action': action,
            'Cash': cash,
            'BTC': btc,
            'Total_Value': total_value
        })
        
    return pd.DataFrame(ledger)

def main():
    # Configuration
    DAYS = 60
    START_PRICE = 60000
    VOLATILITY = 0.03
    INITIAL_CASH = 10000
    
    # Simulation
    # We don't set a seed here to allow random runs, but for reproducibility during dev we could.
    # To ensure the user sees something interesting, we could potentially retry if no trades happen? 
    # But that might be faking it. Random is random.
    prices = simulate_btc_prices(days=DAYS, start_price=START_PRICE, volatility=VOLATILITY)
    
    # Processing
    df = process_data(prices)
    
    # Strategy
    result_df = run_strategy(df, initial_cash=INITIAL_CASH)
    
    # Formatting Output
    print(f"{'Day':<4} | {'Price':<10} | {'MA7':<10} | {'MA30':<10} | {'Action':<14} | {'Cash':<10} | {'BTC':<10} | {'Value':<10}")
    print("-" * 105)
    
    for _, row in result_df.iterrows():
        day = int(row['Day'])
        price = f"${row['Price']:,.2f}"
        ma7 = f"${row['MA7']:,.2f}" if not np.isnan(row['MA7']) else "NaN"
        ma30 = f"${row['MA30']:,.2f}" if not np.isnan(row['MA30']) else "NaN"
        action = row['Action']
        cash = f"${row['Cash']:,.2f}"
        btc = f"{row['BTC']:.4f}"
        val = f"${row['Total_Value']:,.2f}"
        
        # Highlight trades
        if action in ["Buy", "Sell"]:
            action_str = f"*** {action} ***"
        else:
            action_str = action
            
        print(f"{day:<4} | {price:<10} | {ma7:<10} | {ma30:<10} | {action_str:<14} | {cash:<10} | {btc:<10} | {val:<10}")

    # Final Performance
    final_value = result_df.iloc[-1]['Total_Value']
    profit = final_value - INITIAL_CASH
    return_pct = (profit / INITIAL_CASH) * 100
    
    print("\n" + "="*40)
    print("FINAL PORTFOLIO PERFORMANCE")
    print("="*40)
    print(f"Initial Investment: ${INITIAL_CASH:,.2f}")
    print(f"Final Portfolio Value: ${final_value:,.2f}")
    print(f"Net Profit/Loss: ${profit:,.2f}")
    print(f"Return: {return_pct:.2f}%")
    print("="*40)

if __name__ == "__main__":
    main()
