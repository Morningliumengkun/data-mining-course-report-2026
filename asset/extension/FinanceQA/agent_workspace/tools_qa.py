"""Company-scoped tools. The model never supplies SQL or filenames."""
import re

from retrieval import search

REVENUE = "RevenueFromContractWithCustomerExcludingAssessedTax"
ALIASES = {
    "revenue": [REVENUE, "Revenues", "SalesRevenueNet"],
    "sales": [REVENUE, "Revenues", "SalesRevenueNet"],
    "profit": ["NetIncomeLoss", "OperatingIncomeLoss", "GrossProfit"],
    "net income": ["NetIncomeLoss", "ProfitLoss"],
    "operating income": ["OperatingIncomeLoss"],
    "cash": ["CashAndCashEquivalentsAtCarryingValue"],
    "debt": ["LongTermDebtCurrent", "LongTermDebtNoncurrent", "LongTermDebt"],
    "assets": ["Assets", "AssetsCurrent"],
}
FACT_SQL = """
SELECT id, end_date, fact_value, unit, fact_category, frame, filed_date, accession_number
FROM financial_facts
WHERE cik=? AND fact_name=? AND form_type='10-K' AND fact_value IS NOT NULL
  AND end_date IN (SELECT report_date FROM filings WHERE cik=? AND form='10-K')
  AND (frame IS NULL OR frame NOT GLOB '*Q[1-4]')
ORDER BY end_date DESC, filed_date DESC, id DESC
"""


def spec(name, description, properties, required):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": required},
    }}


STRING = {"type": "string"}
NUMBER = {"type": "number"}
TOOLS = [
    spec("find_metrics", "Find available 10-K tag names for one concept such as revenue or debt.",
         {"query": STRING}, ["query"]),
    spec("get_facts", "Read a single exact tag for the latest fiscal year ends. "
         "Values in original units. Empty frame or conflicting values require checking the annual table.",
         {"metric": STRING, "years": {"type": "integer"}}, ["metric"]),
    spec("search_filing", "Search local 10-K reports by keywords. Optional year is the report end year. "
         "Item section examples: 1, 1A, 7, 7A, 8. Omit filters or try synonyms if empty.",
         {"query": STRING, "year": {"type": "integer"}, "section": STRING}, ["query"]),
    spec("calculate", "growth = (a/b-1)*100, ratio = a/b*100, difference = a-b. "
         "Use comparable values; a is current or numerator, b is prior or denominator.",
         {"operation": {"type": "string", "enum": ["growth", "ratio", "difference"]},
          "a": NUMBER, "b": NUMBER}, ["operation", "a", "b"]),
]


def calculate(operation, a, b):
    if operation == "difference":
        return {"value": round(a - b, 6), "formula": "a - b"}
    if b == 0:
        return {"error": "Zero denominator. Report the absolute change instead."}
    if operation == "growth":
        return {"value": round((a / b - 1) * 100, 6), "formula": "(a/b - 1) * 100", "unit": "%"}
    if operation == "ratio":
        return {"value": round(a / b * 100, 6), "formula": "a/b * 100", "unit": "%"}
    return {"error": "Use growth, ratio, or difference."}


class CompanyTools:
    def __init__(self, db, index, cik, mode):
        self.db, self.index, self.cik, self.mode = db, index, cik, mode
        self.name = db.execute("SELECT name FROM companies WHERE cik=?", (cik,)).fetchone()[0]
        self.reports = [r[0] for r in index.execute(
            "SELECT DISTINCT file FROM docs WHERE cik=? ORDER BY file DESC", (cik,))]
        self.actions = {"find_metrics": self.find_metrics, "get_facts": self.get_facts,
                        "search_filing": self.search_filing, "calculate": calculate}

    def find_metrics(self, query):
        names = [r[0] for r in self.db.execute(
            "SELECT DISTINCT fact_name FROM financial_facts WHERE cik=? AND form_type='10-K'",
            (self.cik,))]
        q = query.strip().lower()
        preferred = ALIASES.get(q, [])
        if self.mode == "enhanced":
            if "deferred revenue" in q or "contract liability" in q:
                preferred = ["ContractWithCustomerLiabilityCurrent", "ContractWithCustomerLiabilityNoncurrent",
                             "DeferredRevenueCurrent", "DeferredRevenueNoncurrent"]
            elif "contract" in q and "asset" in q:
                preferred = ["ContractWithCustomerAssetNetCurrent", "ContractWithCustomerAssetNetNoncurrent"]
            elif q in ("total revenue", "operating revenues", "railway operating revenues"):
                preferred = ALIASES["revenue"]
            names = [r[0] for r in self.db.execute("""SELECT DISTINCT fact_name FROM financial_facts
                WHERE cik=? AND form_type='10-K' AND fact_value IS NOT NULL
                AND end_date IN (SELECT report_date FROM filings WHERE cik=? AND form='10-K')
                AND (frame IS NULL OR frame NOT GLOB '*Q[1-4]')""", (self.cik, self.cik))]
        words = re.findall("[a-z]+", q)
        def score(tag):
            if tag in preferred:
                return 100 - preferred.index(tag)
            return sum(w in tag.lower() for w in words)
        return sorted((n for n in names if score(n)), key=lambda n: (-score(n), len(n), n))[:12]

    def get_facts(self, metric, years=4):
        rows = self.db.execute(FACT_SQL, (self.cik, metric, self.cik))
        dates, latest, output = set(), {}, []
        for row in rows:
            date = row["end_date"]
            if date not in dates and len(dates) >= years:
                break
            dates.add(date)
            # Skip re-disclosures. Keep distinct values within the same filing visible.
            key = date, row["unit"], row["fact_category"]
            if latest.setdefault(key, row["accession_number"]) == row["accession_number"]:
                output.append(dict(row))
        return output

    def search_filing(self, query, year=None, section=None):
        return search(self.index, self.cik, query, year, None if self.mode == "flat" else section,
                      enhanced=self.mode == "enhanced")
