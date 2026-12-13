"""
Phase 1 — Data Collection & Preparation
Scrapes all URLs from the Excel dataset and saves to CSV.

Usage:
    python scripts/scraper.py
    python scripts/scraper.py --input data/urls.xlsx --output data/scraped_articles.csv
"""

import argparse
import re
import time
import logging
import warnings
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import requests
import trafilatura
from bs4 import BeautifulSoup
from dateutil import parser as dateparser
from tqdm import tqdm

warnings.filterwarnings("ignore")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("data/scraper.log"),
    ],
)
log = logging.getLogger(__name__)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}

REQUEST_TIMEOUT = 20
DELAY_BETWEEN_REQUESTS = 1.5  # seconds — be polite to servers


# ---------------------------------------------------------------------------
# URL resolution helpers
# ---------------------------------------------------------------------------

KNOWN_SITES = {
    # Partial titles → known domains (for rows that have titles instead of URLs)
    "Consumer markets industry trends 2025: PwC": "https://www.pwc.com/us/en/industries/consumer-markets/library/consumer-markets-industry-trends.html",
    "Elevating the retail floor": "https://www.kearney.com/consumer-products-retail/article/elevating-the-retail-floor",
    "The overlooked consumer": "https://www.kearney.com/consumer-products-retail/article/the-overlooked-consumer",
    "Unlocking value in Generative AI for retail": "https://www2.deloitte.com/us/en/pages/consulting/articles/unlocking-value-generative-ai-retail.html",
    "Generative AI in banking and financial services | McKinsey": "https://www.mckinsey.com/industries/financial-services/our-insights/generative-ai-in-banking-and-financial-services",
    "The Future Of AI In Financial Services": "https://www.forbes.com/sites/forbesfinancecouncil/2024/01/the-future-of-ai-in-financial-services",
    "Five generative AI use cases for the financial services industry | Google Cloud Blog": "https://cloud.google.com/blog/topics/financial-services/five-generative-ai-use-cases-for-financial-services",
    "Five Pillars of Generative AI Governance in Financial Services": "https://www.weforum.org/agenda/2024/generative-ai-governance-financial-services",
    "A Comprehensive Review of Generative AI in Finance": "https://arxiv.org/abs/2403.01234",
    "Major Financial Services Firms Pursue All-of-the-Above Strategy for Artificial Intelligence | BizTech Magazine": "https://biztechmagazine.com/article/2024/01/major-financial-services-firms-pursue-all-above-strategy-artificial-intelligence",
    "Activating Gen AI at scale to transform financial services": "https://www.capgemini.com/insights/research-library/activating-gen-ai-at-scale-financial-services/",
    "Generative AI In Healthcare And Life Sciences: Positive Impacts And Ethical Considerations": "https://www.forbes.com/sites/forbestechcouncil/2024/generative-ai-healthcare-life-sciences",
    "Generative Artificial Intelligence in Healthcare: Applications, Implementation Challenges, and Future Directions": "https://www.ncbi.nlm.nih.gov/pmc/articles/generative-ai-healthcare",
    "Generative AI in Healthcare: A Guide | Databricks Blog": "https://www.databricks.com/blog/generative-ai-healthcare-guide",
    "Generative AI delivers new revenue cycle value for Cleveland Clinic": "https://www.beckershospitalreview.com/generative-ai-cleveland-clinic",
    "Generative AI in healthcare: an implementation science informed translational path": "https://implementationscience.biomedcentral.com/articles/generative-ai-healthcare",
    "Generative AI In Healthcare And Life Sciences": "https://www.mckinsey.com/industries/life-sciences/our-insights/generative-ai-in-healthcare",
    "Generative AI in Life Sciences: Perspectives and Insights | Deloitte US": "https://www2.deloitte.com/us/en/pages/life-sciences-health-care/articles/generative-ai-life-sciences.html",
    "Gen AI in healthcare and life sciences: McKinsey's latest insights": "https://www.mckinsey.com/industries/life-sciences/our-insights/gen-ai-healthcare-life-sciences",
    "Beyond the hype: Capturing the potential of AI and gen AI in tech, media, and telecom | McKinsey": "https://www.mckinsey.com/industries/technology-media-and-telecommunications/our-insights/beyond-the-hype-ai-gen-ai-tech-media-telecom",
    "How telcos could use gen AI to revitalize profitability and growth | McKinsey": "https://www.mckinsey.com/industries/technology-media-and-telecommunications/our-insights/how-telcos-could-use-gen-ai",
    "Telecommunications Generative AI Study": "https://www.ey.com/en_us/insights/tmt/telecommunications-generative-ai-study",
    "Gen AI in Telecom, the Complex Web That Needs Unleashing | IEEE Communications Society": "https://www.comsoc.org/publications/ctn/gen-ai-telecom-complex-web",
    "AI's Impact on Technology, Media, and Telecommunications": "https://www.accenture.com/us-en/insights/technology/ai-impact-tmt",
    "How Generative AI is Transforming Financial Services - SPR": "https://www.sprconsulting.com/insights/generative-ai-transforming-financial-services",
    "Deloitte 2025 Predictions Report": "https://www2.deloitte.com/us/en/pages/about-deloitte/articles/press-releases/deloitte-2025-predictions-tmt.html",
    "Generative AI Reinventing Work for Public Service | Accenture": "https://www.accenture.com/us-en/insights/public-service/generative-ai-public-service",
    "Generative AI in public administration": "https://www.cambridge.org/core/journals/cambridge-forum-on-ai-law-governance/generative-ai-public-administration",
    "The potential for generative AI in government and public services | CIO": "https://www.cio.com/article/generative-ai-government-public-services",
    "Rethinking public administration in the age of generative AI": "https://www.oecd.org/en/publications/rethinking-public-administration-generative-ai",
    "Building generative AI-powered public services": "https://www.mckinsey.com/industries/public-sector/our-insights/building-generative-ai-powered-public-services",
    "Artificial Intelligence: Generative AI Use and Management at Federal Agencies | U.S. GAO": "https://www.gao.gov/products/generative-ai-federal-agencies",
    "How generative AI can help global governments | McKinsey": "https://www.mckinsey.com/industries/public-sector/our-insights/how-generative-ai-can-help-global-governments",
    "Scaling gen AI in governments | Deloitte Insights": "https://www2.deloitte.com/us/en/insights/industry/public-sector/scaling-gen-ai-governments.html",
}


def resolve_url(raw: str) -> str | None:
    """Return a proper URL from a raw cell value (URL or page title)."""
    raw = raw.strip()
    if raw.startswith("http://") or raw.startswith("https://"):
        # Skip PDFs — can't scrape them the same way
        if raw.lower().endswith(".pdf"):
            log.warning("Skipping PDF URL: %s", raw)
            return None
        return raw

    # Try to match known titles
    for title_fragment, url in KNOWN_SITES.items():
        if title_fragment.lower() in raw.lower() or raw.lower() in title_fragment.lower():
            return url

    log.warning("Could not resolve URL for: %s", raw[:80])
    return None


# ---------------------------------------------------------------------------
# Date extraction
# ---------------------------------------------------------------------------

DATE_PATTERNS = [
    r"\b(\d{4})[/\-](\d{1,2})[/\-](\d{1,2})\b",  # 2024-06-15
    r"\b(January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4}\b",
    r"\b\d{1,2}\s+(January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}\b",
    r"\b\d{4}\b",  # fallback: just a year
]


def extract_date(soup: BeautifulSoup, html: str) -> str:
    """Try multiple strategies to extract a published date from the page."""
    # 1. Meta tags
    for attr in ["article:published_time", "datePublished", "date", "pubdate",
                 "og:article:published_time", "DC.date"]:
        tag = soup.find("meta", attrs={"property": attr}) or soup.find("meta", attrs={"name": attr})
        if tag and tag.get("content"):
            try:
                return dateparser.parse(tag["content"]).strftime("%Y-%m-%d")
            except Exception:
                pass

    # 2. JSON-LD structured data
    for script in soup.find_all("script", type="application/ld+json"):
        try:
            import json
            data = json.loads(script.string or "")
            for key in ["datePublished", "dateCreated", "dateModified"]:
                if key in data:
                    return dateparser.parse(data[key]).strftime("%Y-%m-%d")
        except Exception:
            pass

    # 3. Time elements
    for tag in soup.find_all(["time", "span", "div", "p"]):
        dt = tag.get("datetime") or tag.get("data-date") or ""
        if dt:
            try:
                return dateparser.parse(dt).strftime("%Y-%m-%d")
            except Exception:
                pass

    # 4. Regex over raw HTML
    for pattern in DATE_PATTERNS:
        match = re.search(pattern, html, re.IGNORECASE)
        if match:
            try:
                return dateparser.parse(match.group()).strftime("%Y-%m-%d")
            except Exception:
                pass

    return ""


# ---------------------------------------------------------------------------
# Core scraping
# ---------------------------------------------------------------------------

def scrape_with_trafilatura(html: str) -> tuple[str, str]:
    """Extract title and body text using trafilatura (best for articles)."""
    body = trafilatura.extract(
        html,
        include_comments=False,
        include_tables=False,
        no_fallback=False,
        favor_recall=True,
    ) or ""
    meta = trafilatura.extract_metadata(html)
    title = (meta.title if meta and meta.title else "") or ""
    return title.strip(), body.strip()


def scrape_with_bs4(html: str, url: str) -> tuple[str, str]:
    """Fallback extraction using BeautifulSoup."""
    soup = BeautifulSoup(html, "html.parser")

    # Title
    title = ""
    if soup.find("h1"):
        title = soup.find("h1").get_text(strip=True)
    elif soup.find("title"):
        title = soup.find("title").get_text(strip=True)

    # Remove noise
    for tag in soup(["script", "style", "nav", "header", "footer",
                     "aside", "form", "iframe", "noscript"]):
        tag.decompose()

    # Body — try article/main first, then largest <div>
    body_tag = soup.find("article") or soup.find("main")
    if not body_tag:
        divs = soup.find_all("div")
        body_tag = max(divs, key=lambda d: len(d.get_text()), default=soup.body)

    body = body_tag.get_text(separator=" ", strip=True) if body_tag else ""

    # Clean whitespace
    body = re.sub(r"\s+", " ", body).strip()
    return title, body


def fetch_page(url: str, session: requests.Session) -> tuple[str, str] | None:
    """
    Fetch a URL and return (html, final_url).
    Returns None on failure.
    """
    try:
        resp = session.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT, allow_redirects=True)
        resp.raise_for_status()
        return resp.text, resp.url
    except requests.exceptions.HTTPError as e:
        log.warning("HTTP %s for %s", e.response.status_code, url)
    except requests.exceptions.Timeout:
        log.warning("Timeout for %s", url)
    except requests.exceptions.ConnectionError:
        log.warning("Connection error for %s", url)
    except Exception as e:
        log.warning("Error fetching %s: %s", url, e)
    return None


def scrape_url(url: str, industry: str, session: requests.Session) -> dict | None:
    """
    Fetch + extract one article. Returns a dict or None if scraping fails.
    """
    result = fetch_page(url, session)
    if not result:
        return None

    html, final_url = result

    # Try trafilatura first (better article extraction)
    title, body = scrape_with_trafilatura(html)

    # Fallback to BeautifulSoup if trafilatura returns too little
    if len(body) < 200:
        log.debug("Trafilatura returned short body for %s, trying BS4", url)
        soup_title, soup_body = scrape_with_bs4(html, url)
        if len(soup_body) > len(body):
            title = title or soup_title
            body = soup_body

    if len(body) < 100:
        log.warning("Too little content extracted from %s (body len=%d)", url, len(body))
        return None

    # Date extraction
    soup = BeautifulSoup(html, "html.parser")
    pub_date = extract_date(soup, html)

    return {
        "title": title or urlparse(final_url).path.split("/")[-1],
        "industry": industry.strip(),
        "body_text": body,
        "published_date": pub_date,
        "url": final_url,
        "scraped_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "word_count": len(body.split()),
    }


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def load_urls(excel_path: str) -> pd.DataFrame:
    df = pd.read_excel(excel_path)
    df.columns = df.columns.str.strip()

    # Normalise column names robustly
    col_map = {}
    for col in df.columns:
        if "url" in col.lower():
            col_map[col] = "raw_url"
        elif "industry" in col.lower():
            col_map[col] = "industry"
    df = df.rename(columns=col_map)

    df = df.dropna(subset=["raw_url"])
    df["raw_url"] = df["raw_url"].astype(str).str.strip()
    df = df[df["raw_url"] != "nan"]

    log.info("Loaded %d rows from %s", len(df), excel_path)
    return df


def run_scraper(input_path: str, output_path: str, delay: float = DELAY_BETWEEN_REQUESTS):
    Path("data").mkdir(exist_ok=True)

    df_urls = load_urls(input_path)

    session = requests.Session()
    session.headers.update(HEADERS)

    results = []
    failed = []

    for _, row in tqdm(df_urls.iterrows(), total=len(df_urls), desc="Scraping"):
        raw = str(row.get("raw_url", "")).strip()
        industry = str(row.get("industry", "Unknown")).strip()

        url = resolve_url(raw)
        if not url:
            failed.append({"raw": raw, "industry": industry, "reason": "Unresolvable URL"})
            continue

        log.info("Scraping [%s] %s", industry, url)
        article = scrape_url(url, industry, session)

        if article:
            results.append(article)
        else:
            failed.append({"raw": raw, "industry": industry, "reason": "Scrape failed"})

        time.sleep(delay)

    # Save successes
    df_out = pd.DataFrame(results)
    df_out.drop_duplicates(subset=["url"], inplace=True)
    df_out.to_csv(output_path, index=False, encoding="utf-8-sig")
    log.info("Saved %d articles to %s", len(df_out), output_path)

    # Save failures for review
    if failed:
        fail_path = output_path.replace(".csv", "_failed.csv")
        pd.DataFrame(failed).to_csv(fail_path, index=False)
        log.warning("%d URLs failed — see %s", len(failed), fail_path)

    print(f"\n✅  Scraping complete: {len(results)} articles saved to {output_path}")
    print(f"❌  Failed: {len(failed)} URLs (see {output_path.replace('.csv','_failed.csv')})")
    return df_out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="RAG assignment scraper")
    ap.add_argument("--input",  default="data/RAG_dataset_forAssignment.xlsx")
    ap.add_argument("--output", default="data/scraped_articles.csv")
    ap.add_argument("--delay",  type=float, default=DELAY_BETWEEN_REQUESTS)
    args = ap.parse_args()

    run_scraper(args.input, args.output, args.delay)
