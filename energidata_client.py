import json
import re
import time
from dataclasses import dataclass
from typing import Optional, Any, Dict
import pandas as pd
import requests
import config


@dataclass
class FetchInfo:
    requested_start: str
    requested_end: str
    raw_records: int
    prepared_records: int
    available_start_utc: Optional[str]
    available_end_utc: Optional[str]


class EnergiDataServiceClient:
    """
    Handles lower-level network communication, retries, and rate limits
    for the Energi Data Service endpoint.
    """

    def __init__(self):
        self.dk_tz = config.TIMEZONE_DK

    @staticmethod
    def _extract_wait_seconds_from_429(text: str, default_wait: int = 15) -> int:
        match = re.search(r"Try again in (\d+) seconds", text)
        if match:
            return int(match.group(1)) + 2
        return default_wait

    def _get_with_retry(self, url: str, params: dict, max_retries: int = 6, timeout: int = 60) -> requests.Response:
        for attempt in range(1, max_retries + 1):
            try:
                response = requests.get(url, params=params, timeout=timeout)
                print(response.url)
                result = response.json()
                print(result.keys())
                print(result.get("total"))

                if response.status_code == 200:
                    return response

                if response.status_code == 429:
                    wait_seconds = self._extract_wait_seconds_from_429(response.text)
                    print(f"Rate limit reached (429). Attempt {attempt}/{max_retries}. Retrying in {wait_seconds}s...")
                    time.sleep(wait_seconds)
                    continue

                print(f"\nAPI request failed with status code: {response.status_code}")
                response.raise_for_status()
            except requests.exceptions.RequestException as e:
                if attempt == max_retries:
                    raise RuntimeError(f"Maximum API retry attempts reached due to network error: {e}")
                print(f"Network error on attempt {attempt}/{max_retries}: {e}. Retrying in 5s...")
                time.sleep(5)

        raise RuntimeError("Maximum API retry attempts reached.")

    def fetch_dataset(self, url: str, start: str, end: str,
                      price_area: Optional[str] = config.PRICE_AREA) -> pd.DataFrame:
        """
        Fetches a generic dataset from an Energi Data Service URL endpoint,
        paginating through ALL available records.

        NOTE: this endpoint's "total" field in the response appears to just
        echo back the requested `limit` rather than the true total record
        count matching the query — so pagination must NOT stop based on
        `len(all_records) >= total`. The only reliable stop signal is
        receiving a page with FEWER records than the requested page size
        (i.e. you've reached the actual end of the data).
        """
        filters = {}
        if price_area:
            filters["PriceArea"] = [price_area]

        all_records = []
        offset = 0
        page_size = 20000

        while True:
            params = {
                "start": start,
                "end": end,
                "limit": page_size,
                "offset": offset,
            }
            if filters:
                params["filter"] = json.dumps(filters)

            print(f"Fetching raw data from: {url}")
            print(f"Parameters -> Start: {start}, End: {end}, PriceArea: {price_area}, Offset: {offset}")

            response = self._get_with_retry(url, params)
            result = response.json()
            records = result.get("records", [])

            if not records:
                break

            all_records.extend(records)
            print(f"Retrieved {len(records)} records this page (running total: {len(all_records)})")

            if len(records) < page_size:
                # Got a partial page -> this was the last page, we're done
                break

            offset += page_size

        if not all_records:
            print(f"Warning: No records found for endpoint {url} within time range.")
            return pd.DataFrame()

        df = pd.DataFrame(all_records)
        print(f"Retrieved {len(df)} total raw records from API across all pages.")
        return df

if __name__ == "__main__":
    import pandas as pd

    client = EnergiDataServiceClient()

    now = pd.Timestamp.now(tz="UTC")
    start = (now - pd.Timedelta(days=3)).strftime("%Y-%m-%dT%H:%M")
    end = (now + pd.Timedelta(hours=8)).strftime("%Y-%m-%dT%H:%M")

    df = client.fetch_dataset(config.FORECAST_URL, start, end)

    print(df.head(30))
    #print(result["dataset"])
    #print(result["filters"])
    print(df["Minutes5UTC"].max())
    print(df["TimestampUTC"].max())
    now = pd.Timestamp.now(tz="UTC")
    print("Current UTC:", now)

    start = (now - pd.Timedelta(days=1)).strftime("%Y-%m-%dT%H:%M")
    end = now.strftime("%Y-%m-%dT%H:%M")

    print(start)
    print(end)
