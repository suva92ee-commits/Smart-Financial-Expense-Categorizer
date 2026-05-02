"""
training_data.py
================
Generates a rich labeled dataset for training the ML classifier.

Each sample is a (description, category) pair modeled after real-world
bank statement entries. Run this module directly to preview the dataset:

    python training_data.py
"""

import pandas as pd
import random

# Seed for reproducibility
random.seed(42)

LABELED_SAMPLES: list[tuple[str, str]] = [
    # ── Food ──────────────────────────────────────────────────────────────
    ("Zomato order #8821", "Food"),
    ("Swiggy delivery payment", "Food"),
    ("McDonald's Drive-Thru", "Food"),
    ("Starbucks Coffee #42", "Food"),
    ("Domino's Pizza Online", "Food"),
    ("KFC meal deal", "Food"),
    ("Subway sandwich shop", "Food"),
    ("BigBasket grocery order", "Food"),
    ("D-Mart supermarket", "Food"),
    ("Reliance Fresh grocery", "Food"),
    ("Spencer's retail food", "Food"),
    ("Pizza Hut delivery", "Food"),
    ("Cafe Coffee Day", "Food"),
    ("Barbeque Nation restaurant", "Food"),
    ("Haldirams snacks purchase", "Food"),
    ("Nature's Basket grocery", "Food"),
    ("Lunchbox meal subscription", "Food"),
    ("InstaCart grocery delivery", "Food"),
    ("Whole Foods Market", "Food"),
    ("Chipotle Mexican Grill", "Food"),
    ("Dunkin Donuts coffee", "Food"),
    ("Local bakery purchase", "Food"),
    ("Sushi Palace restaurant bill", "Food"),
    ("Burger King combo meal", "Food"),
    ("UberEats food delivery", "Food"),

    # ── Travel ────────────────────────────────────────────────────────────
    ("Uber ride to airport", "Travel"),
    ("Ola cab booking", "Travel"),
    ("Rapido bike taxi fare", "Travel"),
    ("IndiGo Airlines ticket", "Travel"),
    ("SpiceJet flight booking", "Travel"),
    ("MakeMyTrip hotel booking", "Travel"),
    ("IRCTC train ticket", "Travel"),
    ("GoIbibo flight reservation", "Travel"),
    ("Airbnb accommodation payment", "Travel"),
    ("OYO Rooms booking", "Travel"),
    ("Booking.com hotel stay", "Travel"),
    ("Expedia vacation package", "Travel"),
    ("Petrol station HP fuel", "Travel"),
    ("NHAI toll payment", "Travel"),
    ("Metro smart card recharge", "Travel"),
    ("Lyft ride share", "Travel"),
    ("Enterprise car rental", "Travel"),
    ("Hertz vehicle hire", "Travel"),
    ("Parking fee city centre", "Travel"),
    ("Kayak travel booking", "Travel"),
    ("RedBus bus ticket", "Travel"),
    ("Air India flight PNR", "Travel"),
    ("Fuel Shell petrol pump", "Travel"),
    ("Airport lounge access fee", "Travel"),
    ("Intercity bus booking", "Travel"),

    # ── Bills ─────────────────────────────────────────────────────────────
    ("Airtel mobile postpaid bill", "Bills"),
    ("Jio broadband recharge", "Bills"),
    ("Vodafone Idea prepaid", "Bills"),
    ("BSNL landline bill", "Bills"),
    ("Electricity board MSEDCL", "Bills"),
    ("Water utility bill payment", "Bills"),
    ("Tata Sky DTH recharge", "Bills"),
    ("Netflix monthly subscription", "Bills"),
    ("Amazon Prime membership", "Bills"),
    ("Disney+ Hotstar subscription", "Bills"),
    ("Spotify premium plan", "Bills"),
    ("Adobe Creative Cloud", "Bills"),
    ("Microsoft 365 annual", "Bills"),
    ("LIC insurance premium", "Bills"),
    ("Star Health Insurance EMI", "Bills"),
    ("HDFC home loan EMI", "Bills"),
    ("SBI car loan instalment", "Bills"),
    ("Society maintenance charge", "Bills"),
    ("Gas cylinder booking", "Bills"),
    ("Google One cloud storage", "Bills"),
    ("YouTube Premium subscription", "Bills"),
    ("Apple iCloud+ plan", "Bills"),
    ("Property tax payment MCGM", "Bills"),
    ("Hulu streaming subscription", "Bills"),
    ("Discord Nitro subscription", "Bills"),

    # ── Shopping ──────────────────────────────────────────────────────────
    ("Amazon order #402-8893", "Shopping"),
    ("Flipkart big billion sale", "Shopping"),
    ("Myntra fashion order", "Shopping"),
    ("Ajio clothing purchase", "Shopping"),
    ("Nykaa beauty products", "Shopping"),
    ("Apple Store iPhone accessories", "Shopping"),
    ("Croma electronics store", "Shopping"),
    ("Reliance Digital TV purchase", "Shopping"),
    ("IKEA furniture order", "Shopping"),
    ("H&M clothing online", "Shopping"),
    ("Zara fashion purchase", "Shopping"),
    ("Nike shoes official store", "Shopping"),
    ("Adidas sportswear", "Shopping"),
    ("Puma outlet purchase", "Shopping"),
    ("Decathlon sports equipment", "Shopping"),
    ("Bata footwear store", "Shopping"),
    ("Meesho reseller order", "Shopping"),
    ("Snapdeal electronics deal", "Shopping"),
    ("eBay international order", "Shopping"),
    ("Walmart grocery pickup", "Shopping"),
    ("Target online purchase", "Shopping"),
    ("Best Buy laptop order", "Shopping"),
    ("Samsung Galaxy accessory", "Shopping"),
    ("Boat earphones purchase", "Shopping"),
    ("Etsy handmade goods order", "Shopping"),

    # ── Entertainment ─────────────────────────────────────────────────────
    ("PVR Cinemas movie ticket", "Entertainment"),
    ("INOX multiplex booking", "Entertainment"),
    ("BookMyShow concert ticket", "Entertainment"),
    ("Lollapalooza music festival", "Entertainment"),
    ("Steam game purchase", "Entertainment"),
    ("PlayStation Store top-up", "Entertainment"),
    ("Xbox Game Pass monthly", "Entertainment"),
    ("Escape room booking", "Entertainment"),
    ("Bowling alley fee", "Entertainment"),
    ("Amusement park entry", "Entertainment"),
    ("Zoo ticket online booking", "Entertainment"),
    ("Museum of art entry fee", "Entertainment"),
    ("Twitch subscription creator", "Entertainment"),
    ("Paytm games tournament", "Entertainment"),
    ("Cricbuzz fantasy league", "Entertainment"),
    ("Dream11 contest entry", "Entertainment"),
    ("Netflix movie rental", "Entertainment"),
    ("Comedy show ticket", "Entertainment"),
    ("Theatre play booking", "Entertainment"),
    ("Laser tag arena fee", "Entertainment"),
    ("Virtual reality arcade", "Entertainment"),
    ("Mini golf outing", "Entertainment"),
    ("Club entry cover charge", "Entertainment"),
    ("Theme park annual pass", "Entertainment"),
    ("Karting race track fee", "Entertainment"),

    # ── Health ────────────────────────────────────────────────────────────
    ("Apollo Pharmacy medicines", "Health"),
    ("MedPlus drugstore purchase", "Health"),
    ("1mg online medicines order", "Health"),
    ("Netmeds prescription delivery", "Health"),
    ("Practo doctor consultation", "Health"),
    ("Gold's Gym monthly fee", "Health"),
    ("Cult.fit fitness subscription", "Health"),
    ("Yoga studio membership", "Health"),
    ("Diagnostic lab blood test", "Health"),
    ("MRI scan radiology centre", "Health"),
    ("Dentist clinic appointment", "Health"),
    ("Optician spectacles purchase", "Health"),
    ("Physiotherapy session fee", "Health"),
    ("Hospital OPD charges", "Health"),
    ("Health checkup package", "Health"),
    ("Mental wellness app subscription", "Health"),
    ("Vitamin supplement purchase", "Health"),
    ("Protein powder online order", "Health"),
    ("Naturopath consultation", "Health"),
    ("Eye drops pharmacy", "Health"),

    # ── Education ─────────────────────────────────────────────────────────
    ("Udemy Python course", "Education"),
    ("Coursera certificate programme", "Education"),
    ("Byju's annual subscription", "Education"),
    ("Unacademy Plus plan", "Education"),
    ("Amazon Kindle book purchase", "Education"),
    ("Crossword bookstore buy", "Education"),
    ("College semester fee", "Education"),
    ("School tuition fees", "Education"),
    ("Exam registration fee", "Education"),
    ("IELTS test fee payment", "Education"),
    ("edX professional certificate", "Education"),
    ("Skillshare annual plan", "Education"),
    ("Stationery shop purchase", "Education"),
    ("Chegg study subscription", "Education"),
    ("Workshop registration fee", "Education"),
    ("LinkedIn Learning plan", "Education"),
    ("MasterClass subscription", "Education"),
    ("JEE coaching fee", "Education"),
    ("NEET preparation material", "Education"),
    ("Library membership fee", "Education"),

    # ── Finance ───────────────────────────────────────────────────────────
    ("SBI ATM cash withdrawal", "Finance"),
    ("HDFC NEFT transfer", "Finance"),
    ("Paytm UPI payment received", "Finance"),
    ("Zerodha brokerage charge", "Finance"),
    ("Groww mutual fund SIP", "Finance"),
    ("Upstox trading account fee", "Finance"),
    ("Axis Bank RTGS transfer", "Finance"),
    ("ICICI credit card payment", "Finance"),
    ("CIBIL credit score check", "Finance"),
    ("Income tax payment challan", "Finance"),
    ("GST payment portal", "Finance"),
    ("FD deposit renewal", "Finance"),
    ("Gold bond subscription", "Finance"),
    ("PPF account deposit", "Finance"),
    ("Dividend credited account", "Finance"),
    ("NPS contribution monthly", "Finance"),
    ("Bank processing fee", "Finance"),
    ("IMPS instant transfer", "Finance"),
    ("Stock purchase NSE", "Finance"),
    ("Cashback credited wallet", "Finance"),
]


def get_training_dataframe() -> pd.DataFrame:
    """
    Return the labeled training samples as a pandas DataFrame.

    Returns:
        DataFrame with columns ['Description', 'Category'].
    """
    descriptions, labels = zip(*LABELED_SAMPLES)
    return pd.DataFrame({"Description": list(descriptions), "Category": list(labels)})


if __name__ == "__main__":
    df = get_training_dataframe()
    print(f"Total training samples : {len(df)}")
    print(f"Categories             : {sorted(df['Category'].unique())}")
    print("\nSample counts per category:")
    print(df["Category"].value_counts().to_string())
    print("\nFirst 5 rows:")
    print(df.head().to_string(index=False))
