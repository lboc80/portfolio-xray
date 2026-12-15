"""Synthetic company universe and fund memberships for look-through tests.

A fixed list of invented-but-plausible constituents (real company names are
used only because the aggregation logic keys on them — e.g. the anchored
"Magnificent 7" match and the class-A/class-C merge — and the traps that the
legacy handles: ``SUMITOMO METAL MINING`` must not count as ``META``, an ETF
held inside an ETF must be reclassified). Weights are deterministic functions
of an invented size figure, so every fund is a reproducible subset.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["FUNDS", "UNIVERSE", "Company", "fund_constituents"]


@dataclass(frozen=True)
class Company:
    name: str
    isin: str
    country: str  # English, as issuer files spell it
    sector: str  # GICS name in English
    size: float  # invented free-float size, drives the weights
    region: str  # "US" | "DM" (developed ex-US) | "EM"
    small_cap: bool = False


def _c(
    name: str,
    isin: str,
    country: str,
    sector: str,
    size: float,
    region: str,
    small_cap: bool = False,
) -> Company:
    return Company(name, isin, country, sector, size, region, small_cap)


IT = "Information Technology"
FIN = "Financials"
HC = "Health Care"
CD = "Consumer Discretionary"
CS = "Consumer Staples"
COM = "Communication Services"
IND = "Industrials"
MAT = "Materials"
EN = "Energy"
UT = "Utilities"
RE = "Real Estate"

UNIVERSE: tuple[Company, ...] = (
    # --- US large caps
    _c("APPLE INC", "US0378331005", "United States", IT, 3300, "US"),
    _c("MICROSOFT CORP", "US5949181045", "United States", IT, 3100, "US"),
    _c("NVIDIA CORP", "US67066G1040", "United States", IT, 3000, "US"),
    _c("AMAZON COM INC", "US0231351067", "United States", CD, 2000, "US"),
    _c("ALPHABET INC CLASS A", "US02079K3059", "United States", COM, 1100, "US"),
    _c("ALPHABET INC CLASS C", "US02079K1079", "United States", COM, 1000, "US"),
    _c("META PLATFORMS INC CLASS A", "US30303M1027", "United States", COM, 1400, "US"),
    _c("TESLA INC", "US88160R1014", "United States", CD, 900, "US"),
    _c("BROADCOM INC", "US11135F1012", "United States", IT, 800, "US"),
    _c("BERKSHIRE HATHAWAY INC CLASS B", "US0846707026", "United States", FIN, 950, "US"),
    _c("ELI LILLY", "US5324571083", "United States", HC, 800, "US"),
    _c("JPMORGAN CHASE & CO", "US46625H1005", "United States", FIN, 700, "US"),
    _c("VISA INC CLASS A", "US92826C8394", "United States", FIN, 550, "US"),
    _c("EXXON MOBIL CORP", "US30231G1022", "United States", EN, 500, "US"),
    _c("UNITEDHEALTH GROUP INC", "US91324P1021", "United States", HC, 480, "US"),
    _c("MASTERCARD INC CLASS A", "US57636Q1040", "United States", FIN, 450, "US"),
    _c("PROCTER & GAMBLE", "US7427181091", "United States", CS, 400, "US"),
    _c("JOHNSON & JOHNSON", "US4781601046", "United States", HC, 380, "US"),
    _c("COSTCO WHOLESALE CORP", "US22160K1051", "United States", CS, 370, "US"),
    _c("HOME DEPOT INC", "US4370761029", "United States", CD, 360, "US"),
    _c("ORACLE CORP", "US68389X1054", "United States", IT, 350, "US"),
    _c("SALESFORCE INC", "US79466L3024", "United States", IT, 260, "US"),
    _c("CISCO SYSTEMS INC", "US17275R1023", "United States", IT, 240, "US"),
    _c("ADOBE INC", "US00724F1012", "United States", IT, 200, "US"),
    _c("ADVANCED MICRO DEVICES INC", "US0079031078", "United States", IT, 230, "US"),
    _c("NETFLIX INC", "US64110L1064", "United States", COM, 300, "US"),
    _c("CHEVRON CORP", "US1667641005", "United States", EN, 280, "US"),
    _c("MERCK & CO INC", "US58933Y1054", "United States", HC, 250, "US"),
    _c("COCA-COLA", "US1912161007", "United States", CS, 270, "US"),
    _c("PEPSICO INC", "US7134481081", "United States", CS, 220, "US"),
    _c("WALMART INC", "US9311421039", "United States", CS, 600, "US"),
    _c("ABBVIE INC", "US00287Y1094", "United States", HC, 310, "US"),
    _c("LINDE PLC", "IE000S9YS762", "United States", MAT, 210, "US"),
    _c("ACCENTURE PLC CLASS A", "IE00B4BNMY34", "Ireland", IT, 200, "US"),
    _c("INTEL CORP", "US4581401001", "United States", IT, 100, "US"),
    _c("QUALCOMM INC", "US7475251036", "United States", IT, 180, "US"),
    _c("TEXAS INSTRUMENT INC", "US8825081040", "United States", IT, 170, "US"),
    _c("NEXTERA ENERGY INC", "US65339F1010", "United States", UT, 150, "US"),
    _c("PROLOGIS REIT INC", "US74340W1036", "United States", RE, 110, "US"),
    _c("APPLE HOSPITALITY REIT INC", "US03784Y2000", "United States", RE, 4, "US", True),
    # --- developed ex-US
    _c("ASML HOLDING NV", "NL0010273215", "Netherlands", IT, 350, "DM"),
    _c("NOVO NORDISK CLASS B", "DK0062498333", "Denmark", HC, 300, "DM"),
    _c("SAP", "DE0007164600", "Germany", IT, 280, "DM"),
    _c("NESTLE SA", "CH0038863350", "Switzerland", CS, 260, "DM"),
    _c("LVMH", "FR0000121014", "France", CD, 320, "DM"),
    _c("ROCHE HOLDING PAR AG", "CH0012032048", "Switzerland", HC, 220, "DM"),
    _c("NOVARTIS AG", "CH0012005267", "Switzerland", HC, 210, "DM"),
    _c("SHELL PLC", "GB00BP6MXD84", "United Kingdom", EN, 200, "DM"),
    _c("ASTRAZENECA PLC", "GB0009895292", "United Kingdom", HC, 210, "DM"),
    _c("HSBC HOLDINGS PLC", "GB0005405286", "United Kingdom", FIN, 160, "DM"),
    _c("SIEMENS AG", "DE0007236101", "Germany", IND, 150, "DM"),
    _c("TOTALENERGIES", "FR0000120271", "France", EN, 140, "DM"),
    _c("SCHNEIDER ELECTRIC", "FR0000121972", "France", IND, 130, "DM"),
    _c("ALLIANZ", "DE0008404005", "Germany", FIN, 120, "DM"),
    _c("UNILEVER PLC", "GB00B10RZP78", "United Kingdom", CS, 120, "DM"),
    _c("AIRBUS", "NL0000235190", "France", IND, 110, "DM"),
    _c("ENEL", "IT0003128367", "Italy", UT, 80, "DM"),
    _c("INTESA SANPAOLO", "IT0000072618", "Italy", FIN, 75, "DM"),
    _c("BANCO SANTANDER SA", "ES0113900J37", "Spain", FIN, 90, "DM"),
    _c("TOYOTA MOTOR CORP", "JP3633400001", "Japan", CD, 260, "DM"),
    _c("SONY GROUP CORP", "JP3435000009", "Japan", CD, 120, "DM"),
    _c("MITSUBISHI UFJ FINANCIAL GROUP INC", "JP3902900004", "Japan", FIN, 110, "DM"),
    _c("KEYENCE CORP", "JP3236200006", "Japan", IT, 90, "DM"),
    _c("COMMONWEALTH BANK OF AUSTRALIA", "AU000000CBA7", "Australia", FIN, 130, "DM"),
    _c("BHP GROUP LTD", "AU000000BHP4", "Australia", MAT, 120, "DM"),
    _c("ROYAL BANK OF CANADA", "CA7800871021", "Canada", FIN, 150, "DM"),
    _c("SHOPIFY INC CLASS A", "CA82509L1076", "Canada", IT, 90, "DM"),
    _c("RHEINMETALL AG", "DE0007030009", "Germany", IND, 60, "DM"),
    _c("FERRARI NV", "NL0011585146", "Italy", CD, 70, "DM"),
    # --- emerging
    _c("TAIWAN SEMICONDUCTOR MANUFACTURING", "TW0002330008", "Taiwan", IT, 900, "EM"),
    _c("TENCENT HOLDINGS LTD", "KYG875721634", "China", COM, 450, "EM"),
    _c("SAMSUNG ELECTRONICS LTD", "KR7005930003", "Korea (South)", IT, 350, "EM"),
    _c("ALIBABA GROUP HOLDING LTD", "KYG017191142", "China", CD, 220, "EM"),
    _c("RELIANCE INDUSTRIES LTD", "INE002A01018", "India", EN, 200, "EM"),
    _c("HDFC BANK LTD", "INE040A01034", "India", FIN, 150, "EM"),
    _c("MEITUAN CLASS B", "KYG596691041", "China", CD, 90, "EM"),
    _c("VALE SA", "BRVALEACNOR0", "Brazil", MAT, 70, "EM"),
    _c("PETROBRAS", "BRPETRACNPR6", "Brazil", EN, 60, "EM"),
    _c("AL RAJHI BANK", "SA0007879113", "Saudi Arabia", FIN, 80, "EM"),
    _c("NASPERS LTD CLASS N", "ZAE000015889", "South Africa", CD, 50, "EM"),
    _c("INFOSYS LTD", "INE009A01021", "India", IT, 90, "EM"),
    _c("SK HYNIX INC", "KR7000660001", "Korea (South)", IT, 110, "EM"),
    _c("PDD HOLDINGS INC", "US7223041028", "China", CD, 120, "EM"),
    _c("ISHARES MSCI INDIA UCITS ETF", "IE00BZCQB185", "Ireland", "", 60, "EM"),
    # --- small caps (world)
    _c("AXON ENTERPRISE INC", "US05464C1018", "United States", IND, 30, "US", True),
    _c("CARVANA CO CLASS A", "US1468691027", "United States", CD, 22, "US", True),
    _c("SPROUTS FARMERS MARKET INC", "US85208M1027", "United States", CS, 14, "US", True),
    _c("COMFORT SYSTEMS USA INC", "US1999081045", "United States", IND, 15, "US", True),
    _c("INSMED INC", "US4576693075", "United States", HC, 13, "US", True),
    _c("FLUOR CORP", "US3434121022", "United States", IND, 9, "US", True),
    _c("HIMS & HERS HEALTH INC", "US4330001060", "United States", HC, 8, "US", True),
    _c("VIKING THERAPEUTICS INC", "US92686J1060", "United States", HC, 4, "US", True),
    _c("EMCOR GROUP INC", "US29084Q1004", "United States", IND, 16, "US", True),
    _c("MUELLER INDUSTRIES INC", "US6247581084", "United States", IND, 7, "US", True),
    _c("SUMCO CORP", "JP3322930003", "Japan", IT, 5, "DM", True),
    _c("SUMITOMO METAL MINING", "JP3402600005", "Japan", MAT, 12, "DM", True),
    _c("ELIS SA", "FR0012435121", "France", IND, 5, "DM", True),
    _c("BANK OF IRELAND GROUP PLC", "IE00BD1RP616", "Ireland", FIN, 9, "DM", True),
    _c("DE LONGHI SPA", "IT0003115950", "Italy", CD, 4, "DM", True),
    _c("BRUNELLO CUCINELLI", "IT0004764699", "Italy", CD, 6, "DM", True),
    _c("SPIRAX GROUP PLC", "GB00BWFGQN14", "United Kingdom", IND, 6, "DM", True),
    _c("CARGOJET INC", "CA2148881001", "Canada", IND, 2, "DM", True),
    _c("NIBE INDUSTRIER AB CLASS B", "SE0015988019", "Sweden", IND, 8, "DM", True),
    _c("PANDORA", "DK0060252690", "Denmark", CD, 10, "DM", True),
)


def fund_constituents(fund: str) -> list[Company]:
    """Members of a synthetic fund, in universe order (weights ∝ size)."""
    if fund == "world":
        return [c for c in UNIVERSE if c.region in ("US", "DM") and not c.small_cap]
    if fund == "sp500":
        return [c for c in UNIVERSE if c.region == "US" and not c.small_cap]
    if fund == "em":
        return [c for c in UNIVERSE if c.region == "EM"]
    if fund == "europe":
        eu = {
            "Netherlands",
            "Denmark",
            "Germany",
            "Switzerland",
            "France",
            "United Kingdom",
            "Italy",
            "Spain",
            "Sweden",
            "Ireland",
        }
        return [c for c in UNIVERSE if c.region == "DM" and c.country in eu and not c.small_cap]
    if fund == "smallcap":
        return [c for c in UNIVERSE if c.small_cap]
    if fund == "it_sector":
        return [c for c in UNIVERSE if c.region == "US" and c.sector == IT and not c.small_cap]
    if fund == "quality":
        big = [c for c in UNIVERSE if c.region in ("US", "DM") and not c.small_cap]
        return [c for c in big if c.sector in (IT, HC, CS, FIN) and c.size >= 200]
    raise KeyError(fund)


#: Source identifier (as it appears in the URL) -> synthetic fund.
FUNDS: dict[str, str] = {
    # iShares portfolio ids
    "251882": "world",
    "253743": "sp500",
    "264659": "em",
    "296576": "smallcap",
    "280510": "it_sector",
    "270048": "quality",
    # Xtrackers ISINs
    "LU0274209237": "europe",
    # SPDR tickers
    "spyw-gy": "world",
    "spy5-gy": "sp500",
    "spym-gy": "em",
    "spye-gy": "europe",
}
