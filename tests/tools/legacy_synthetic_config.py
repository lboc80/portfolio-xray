"""Synthetic ``PORTFOLIO_CONFIG`` block for running the unmodified legacy v4.10.

The user's own copy of the legacy script carries the real portfolio. The
reference dump must stay synthetic, so ``make_reference`` replaces the real
block with this one at load time (the file on disk is never modified). It
mirrors the scrubbed v4.6 block (same 8 ETFs, BTP and bounds as
``examples/``) plus the names introduced by v4.10: ``EF_NUCLEO`` and
``ALIQUOTE_FISCALI``; ``EF_SCENARI`` holds only two extra scenarios because
v4.10 generates the frontier scenarios from the CSV.

Everything below is illustrative: no real account, amount or holding.
"""

from __future__ import annotations

SYNTHETIC_PORTFOLIO_CONFIG = """\
# --- 1. ISIN -> ticker Yahoo Finance (.DE = Xetra) ---
ISIN_TO_YF = {
    "IE00B4L5Y983": "EUNL.DE",   # iShares Core MSCI World (core)
    "IE00B5BMR087": "SXR8.DE",   # iShares Core S&P 500
    "IE00BKM4GZ66": "IS3N.DE",   # iShares Core MSCI EM IMI
    "LU0274209237": "XMEU.DE",   # Xtrackers MSCI Europe 1C
    "IE00BF4RFH31": "IUSN.DE",   # iShares MSCI World Small Cap
    "IE00B3WJKG14": "QDVE.DE",   # iShares S&P 500 Information Technology
    "LU0290358497": "XEON.DE",   # Xtrackers II EUR Overnight Rate Swap (monetario)
    "IE00BP3QZ601": "IS3Q.DE",   # iShares Edge MSCI World Quality Factor
}

_ISIN_PER_TICKER = {t: i for i, t in ISIN_TO_YF.items()}

# --- 1a. Quotazioni alternative su Yahoo (stesso ISIN, altra borsa) ---
TICKER_ALTERNATIVI = {
    "EUNL.DE": ["SWDA.MI"],
}

# --- 1b. Cosa fare se il CSV contiene un ISIN non mappato ---
ISIN_SCONOSCIUTO_BLOCCA = True

# --- 3. Fallback valore totale portafoglio (usato solo senza totale in testata) ---
VALORE_TOTALE_PORTAFOGLIO = 124_000.00

# --- 4. VINCOLI PER-TICKER per l'ottimizzatore (min%, max%) ---
BL_ETF_BOUNDS = {
    "EUNL.DE": (0.30, 0.65),
    "SXR8.DE": (0.00, 0.25),
    "IS3N.DE": (0.03, 0.20),
    "XMEU.DE": (0.03, 0.20),
    "IUSN.DE": (0.00, 0.15),
    "QDVE.DE": (0.00, 0.15),
    "XEON.DE": (0.05, 0.20),
    "IS3Q.DE": (0.00, 0.15),
}

# --- 5. VIEW BLACK-LITTERMAN ---
BL_VIEWS = [
    {"tipo": "relativa", "asset": ("QDVE.DE", "EUNL.DE"),
     "rendimento": 0.03, "confidenza": 0.25},
]

# --- 6. TITOLI A REDDITO FISSO ---
BL_FIXED_INCOME = [
    {
        "isin":            "IT0005547408",
        "nome":            "BTP VALORE GIU27",
        "tipo":            "BTP",
        "valore_attuale":  None,           # compilato dal CSV
        "nominale":        8000.0,
        "godimento":       date(2023, 6, 13),
        "scadenza":        date(2027, 6, 13),
        "step_up":         [(date(2023, 6, 13), date(2025, 6, 13), 0.0325),
                            (date(2025, 6, 13), date(2027, 6, 13), 0.0400)],
        "cedola_freq":     4,
        "premio_finale_pct": 0.5,
        "vol_annua":       0.020,
    },
]
BOND_ISIN = {b["isin"] for b in BL_FIXED_INCOME}

# --- 7. PROXY STORICI per ETF con storia corta ---
PROXY_LUNGO = {
    "EUNL.DE": "URTH",     # MSCI World (dal 2012)
    "SXR8.DE": "SPY",      # S&P 500 (dal 1993)
    "IS3N.DE": "EEM",      # MSCI Emerging Markets (dal 2003)
    "XMEU.DE": "IEUR",     # MSCI Europe (dal 2014)
    "IUSN.DE": "SCZ",      # EAFE Small Cap (dal 2007)
    "QDVE.DE": "XLK",      # Technology Select Sector (dal 1998)
    "XEON.DE": None,       # monetario: nessun replay storico
    "IS3Q.DE": "QUAL",     # MSCI USA Quality (dal 2013)
}
PROXY_LUNGO_FALLBACK = {
    "EUNL.DE": "IOO",      # iShares Global 100 (dal 2000): copre il 2008
    "XMEU.DE": "VGK",      # FTSE Europe (dal 2005)
    "IUSN.DE": "IWM",      # Russell 2000 (dal 2000)
    "IS3Q.DE": "IOO",
}
BETA_FALLBACK = {
    "EUNL.DE": 1.00, "SXR8.DE": 1.00, "IS3N.DE": 1.10, "XMEU.DE": 0.95,
    "IUSN.DE": 1.15, "QDVE.DE": 1.30, "XEON.DE": 0.00, "IS3Q.DE": 0.90,
}
VALUTA_PROXY = {}
TICKER_MONETARI = {"XEON.DE"}

# --- 8. ESPOSIZIONE VALUTARIA per ETF (stime approssimate, somma 1.0) ---
CURRENCY_MAP = {
    "EUNL.DE": {"USD": 0.70, "JPY": 0.06, "GBP": 0.04, "CAD": 0.03,
                "CHF": 0.03, "EUR": 0.09, "ALTRO": 0.05},
    "SXR8.DE": {"USD": 1.00},
    "IS3N.DE": {"EM": 0.80, "ALTRO": 0.20},
    "XMEU.DE": {"EUR": 0.55, "GBP": 0.22, "CHF": 0.14, "ALTRO": 0.09},
    "IUSN.DE": {"USD": 0.58, "JPY": 0.11, "GBP": 0.06, "CAD": 0.04,
                "EUR": 0.10, "ALTRO": 0.11},
    "QDVE.DE": {"USD": 1.00},
    "XEON.DE": {"EUR": 1.00},
    "IS3Q.DE": {"USD": 0.72, "JPY": 0.05, "GBP": 0.04, "CHF": 0.04,
                "EUR": 0.09, "ALTRO": 0.06},
}
CURRENCY_AFFIDABILITA = {
    "EUNL.DE": "alta", "SXR8.DE": "alta", "XEON.DE": "alta", "QDVE.DE": "alta",
    "IS3N.DE": "media", "XMEU.DE": "media", "IUSN.DE": "media",
    "IS3Q.DE": "bassa",
}

# --- 10. FONTI DELLE PARTECIPAZIONI (look-through) ---
QDVE_STATICO = {  # dati ILLUSTRATIVI (esempio sintetico), non un factsheet
    "data": "2025-06-30",
    "titoli": [
        ("Apple Inc", "Stati Uniti", 14.20), ("Microsoft Corp", "Stati Uniti", 13.40),
        ("NVIDIA Corp", "Stati Uniti", 12.90), ("Broadcom Inc", "Stati Uniti", 5.10),
        ("Salesforce Inc", "Stati Uniti", 2.30), ("Oracle Corp", "Stati Uniti", 2.10),
        ("Cisco Systems Inc", "Stati Uniti", 2.00), ("Adobe Inc", "Stati Uniti", 1.60),
        ("Accenture PLC", "Irlanda", 1.50), ("Advanced Micro Devices Inc", "Stati Uniti", 1.40),
    ],
    "residui": [("Stati Uniti", 42.50), ("Altri paesi", 1.00)],
    "settore": "Tecnologia",
}
def _SPDR(ticker, nome):
    return {"tipo": "ssga", "ticker": ticker, "nome": nome, "nota": "proxy"}


HOLDINGS_FONTI = {
    "EUNL.DE": [{"tipo": "ishares", "id": 251882,
                 "slug": "ishares-msci-world-ucits-etf-acc-fund",
                 "nome": "iShares Core MSCI World", "nota": "diretto"},
                _SPDR("spyw-gy", "SPDR MSCI World (SPPW)")],
    "SXR8.DE": [{"tipo": "ishares", "id": 253743,
                 "slug": "ishares-sp-500-b-ucits-etf-acc-fund",
                 "nome": "iShares Core S&P 500", "nota": "diretto"},
                _SPDR("spy5-gy", "SPDR S&P 500 (SPY5)")],
    "IS3N.DE": [{"tipo": "ishares", "id": 264659,
                 "slug": "ishares-msci-emerging-markets-imi-ucits-etf",
                 "nome": "iShares Core MSCI EM IMI", "nota": "diretto"},
                _SPDR("spym-gy", "SPDR MSCI EM (SPYM)")],
    "XMEU.DE": [{"tipo": "dws", "isin": "LU0274209237",
                 "nome": "Xtrackers MSCI Europe", "nota": "diretto"}],
    "IUSN.DE": [{"tipo": "ishares", "id": 296576,
                 "slug": "ishares-msci-world-small-cap-ucits-etf",
                 "nome": "iShares MSCI World Small Cap", "nota": "diretto"}],
    "QDVE.DE": [{"tipo": "ishares", "id": 280510,
                 "slug": "ishares-sp-500-information-technology-sector-ucits-etf",
                 "nome": "iShares S&P 500 IT Sector", "nota": "diretto"},
                {"tipo": "statico", "dati": QDVE_STATICO,
                 "nome": "QDVE top 10 (illustrativo)", "nota": "parziale"}],
    "IS3Q.DE": [{"tipo": "ishares", "id": 270048,
                 "slug": "ishares-msci-world-quality-factor-ucits-etf",
                 "nome": "iShares MSCI World Quality", "nota": "diretto"}],
    # XEON (monetario) escluso dal look-through azionario.
}

# --- 9. FRONTIERA: nucleo + scenari generati dal CSV (v4.10) ---
EF_NUCLEO = ["EUNL.DE", "SXR8.DE"]
# Extra hand-written scenarios (the generated ones come from the CSV).
EF_SCENARI = [
    {"nome": "New money 10k -> world + EM", "a": {"EUNL.DE": 0.8, "IS3N.DE": 0.2},
     "denaro_nuovo": 10000},
    {"nome": "Missing ticker (skipped)", "da": {"ZZZZ.DE": 1000}, "a": {"EUNL.DE": 1.0}},
]

# --- 11. ALIQUOTE FISCALI per ticker (eccezioni al default) ---
ALIQUOTE_FISCALI = {"XEON.DE": 0.142}

"""

# MODEL_CONFIG entries that a personal script sets to personal values; applied
# after loading (they are read at call time, not at import time).
SYNTHETIC_MODEL_CONFIG_OVERRIDES: dict[str, object] = {"bl_benchmark": "EUNL.DE"}
