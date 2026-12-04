"""Locust scenarios for InFynd Global MCP API route and filter coverage."""

from __future__ import annotations

import io
import json
import os
import threading
import uuid
import wave
from pathlib import Path
from typing import Any

from locust import HttpUser, between, events, task


ACTIVE_FILTER_COLUMNS = {
    "office_country", "office_state", "office_city", "office_postcode", "office_location_type",
    "hq_country", "hq_state", "hq_city",
    "contact_country", "contact_state", "contact_city",
    "company_employee_range", "company_revenue_range",
    "domain_name", "company_primary_phone", "company_primary_email",
    "contact_full_name", "contact_job_title", "contact_job_function", "contact_job_level",
    "contactability", "company_sector", "company_industry", "industry_keyword",
    "company_sub_industry", "company_sic_label",
    "intent_category", "intent_topic",
}

_sample_lock = threading.Lock()
_sample_names: set[str] = set()
_sample_outputs: list[dict[str, Any]] = []


def _record_sample(
    scenario: str,
    endpoint: str,
    request: dict[str, Any],
    status_code: int,
    response: Any,
) -> None:
    """Keep the first request and response for each scenario for a JSON artifact."""
    with _sample_lock:
        if scenario in _sample_names:
            return
        _sample_names.add(scenario)
        _sample_outputs.append({
            "scenario": scenario,
            "endpoint": endpoint,
            "request": request,
            "status_code": status_code,
            "response": response,
        })


@events.test_stop.add_listener
def write_sample_outputs(environment, **kwargs):
    output_path = Path(os.getenv("LOCUST_JSON_REPORT", "reports/locust-api-responses.json"))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps({
            "note": "First live response captured for each Locust scenario.",
            "host": environment.host,
            "scenarios": _sample_outputs,
        }, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _response_json(response):
    try:
        return response.json()
    except (ValueError, json.JSONDecodeError):
        return {"raw_response": response.text}


def _assert_filter_object(body: Any, expected: set[str], allow_reasoning: bool = False) -> str | None:
    """Check the common include/exclude shape returned by classifier endpoints."""
    if not isinstance(body, dict) or not expected.issubset(body):
        return f"Expected filter fields {sorted(expected)}; got {body}"
    for column in expected:
        value = body[column]
        if not isinstance(value, dict) or not isinstance(value.get("include"), list) or not isinstance(value.get("exclude"), list):
            return f"Malformed {column} filter: {value}"
    if not allow_reasoning and "reasoning" in json.dumps(body).lower():
        return "Classifier response should not include reasoning"
    return None


class InFyndApiUser(HttpUser):
    wait_time = between(1, 3)

    def on_start(self):
        self.user_key = uuid.uuid4().hex[:12]

    def _check_global_chat(
        self,
        scenario: str,
        user_input: str,
        required_columns: set[str] | None = None,
        expected_contactability: set[str] | None = None,
        forbidden_nonempty_columns: set[str] | None = None,
        check_job_title_fallback: bool = False,
        check_job_title_classification: bool = False,
        expected_inclusions: dict[str, set[str]] | None = None,
        expected_empty_columns: set[str] | None = None,
    ):
        endpoint = "/global/global_chat"
        request_body = {
            "user_input": user_input,
            "conv_id": f"locust-{self.user_key}-{scenario}",
        }
        with self.client.post(endpoint, json=request_body, catch_response=True, name=endpoint) as response:
            body = _response_json(response)
            _record_sample(scenario, endpoint, request_body, response.status_code, body)

            if response.status_code != 200:
                response.failure(f"HTTP {response.status_code}: {body}")
                return
            if not isinstance(body, dict) or not isinstance(body.get("filter_response"), list):
                response.failure("Response is missing the filter_response list")
                return

            filters = {item.get("column_name"): item for item in body["filter_response"] if isinstance(item, dict)}
            missing_columns = ACTIVE_FILTER_COLUMNS - set(filters)
            if missing_columns:
                response.failure(f"filter_response is missing active columns: {sorted(missing_columns)}")
                return

            for column in required_columns or set():
                item = filters.get(column, {})
                if not item.get("inclusion"):
                    response.failure(f"Expected a non-empty inclusion for {column}; got {item}")
                    return

            for column, expected_values in (expected_inclusions or {}).items():
                actual = set(filters.get(column, {}).get("inclusion", []))
                if not expected_values.issubset(actual):
                    response.failure(f"Expected {sorted(expected_values)} in {column}; got {sorted(actual)}")
                    return

            for column in expected_empty_columns or set():
                item = filters.get(column, {})
                if item.get("inclusion") or item.get("exclusion"):
                    response.failure(f"Expected {column} to be empty; got {item}")
                    return

            for column in forbidden_nonempty_columns or set():
                item = filters.get(column, {})
                if item.get("inclusion") or item.get("exclusion"):
                    response.failure(f"Expected no industry filter for this request; got {column}: {item}")
                    return

            # An empty set means contactability was not requested and must stay empty.
            if expected_contactability is not None:
                actual = set(filters.get("contactability", {}).get("inclusion", []))
                if actual != expected_contactability:
                    response.failure(
                        "Contactability must contain only explicitly requested values: "
                        f"expected {sorted(expected_contactability)}, got {sorted(actual)}"
                    )
                    return

            if check_job_title_classification:
                if not filters.get("contact_job_level", {}).get("inclusion"):
                    response.failure("Expected job level classification")
                    return
                if not filters.get("contact_job_function", {}).get("inclusion"):
                    response.failure("Expected job function classification")
                    return
                if filters.get("contact_job_title", {}).get("inclusion") or filters.get("contact_job_title", {}).get("exclusion"):
                    response.failure("contact_job_title must be empty when level and function both classify")
                    return

            if check_job_title_fallback and not filters.get("contact_job_title", {}).get("inclusion"):
                response.failure("Expected contact_job_title fallback when level/function cannot both classify")
                return

            response.success()

    def company_and_contact_details(self):
        self._check_global_chat(
            "global-chat-company-contact-details",
            "Find Cedar Vale Analytics, a private limited company, at cedarvale.example, with company email "
            "office@cedarvale.example, primary phone +1-202-555-0147, and a contact named Alice Example.",
            required_columns={
                "domain_name", "company_type", "company_primary_email", "company_primary_phone", "contact_full_name",
            },
            expected_contactability=set(),
            forbidden_nonempty_columns={"company_sector", "company_industry", "industry_keyword"},
        )

    def company_size_and_revenue(self):
        self._check_global_chat(
            "global-chat-size-revenue",
            "Find organizations with 50 to 99 employees and annual revenue from 5 million to 10 million.",
            required_columns={"company_employee_range", "company_revenue_range"},
            expected_contactability=set(),
        )

    def office_location_and_type(self):
        self._check_global_chat(
            "global-chat-office-location",
            "Find businesses with a branch office in Bristol, postcode BS1 4ST.",
            required_columns={
                "office_country", "office_state", "office_city", "office_postcode", "office_location_type",
            },
            expected_contactability=set(),
        )

    def headquarters_location(self):
        self._check_global_chat(
            "global-chat-hq-location",
            "Find businesses headquartered in Edinburgh.",
            required_columns={"hq_country", "hq_state", "hq_city"},
            expected_contactability=set(),
        )

    def contact_location(self):
        self._check_global_chat(
            "global-chat-contact-location",
            "Find records for people based in Cardiff.",
            required_columns={"contact_country", "contact_state", "contact_city"},
            expected_contactability=set(),
        )

    def classified_job_role(self):
        self._check_global_chat(
            "global-chat-job-function-level",
            "Find senior operations contacts.",
            required_columns={"contact_job_level", "contact_job_function"},
            expected_contactability=set(),
            check_job_title_classification=True,
        )

    def fallback_job_title(self):
        self._check_global_chat(
            "global-chat-job-title-fallback",
            "Find Vice Presidents of underwater basket weaving.",
            required_columns={"contact_job_title"},
            expected_contactability=set(),
            check_job_title_fallback=True,
        )

    def food_and_beverage_activity(self):
        self._check_global_chat(
            "global-chat-sector-industry",
            "Find food and beverage companies.",
            required_columns={"company_sector", "company_industry"},
            expected_contactability=set(),
        )

    def unmatched_business_activity(self):
        self._check_global_chat(
            "global-chat-industry-keyword-fallback",
            "Find companies in specialized widget fabrication.",
            required_columns={"industry_keyword"},
            expected_contactability=set(),
        )

    def artificial_intelligence_industry_not_signal(self):
        self._check_global_chat(
            "artificial-intelligence-company-industry-not-signal",
            "Find Artificial Intelligence companies.",
            required_columns={"company_industry"},
            expected_inclusions={"company_industry": {"Artificial Intelligence"}},
            expected_empty_columns={"intent_category", "intent_topic"},
        )

    def contactability_company_email_only(self):
        self._check_global_chat(
            "global-chat-contactability-company-email-only",
            "Only include records explicitly marked Company Emailable.",
            expected_contactability={"Company Emailable"},
        )

    def contactability_contact_phone_only(self):
        self._check_global_chat(
            "global-chat-contactability-contact-phone-only",
            "Only include records explicitly marked Contact Phoneable.",
            expected_contactability={"Contact Phoneable"},
        )

    def contactability_two_explicit_values(self):
        self._check_global_chat(
            "global-chat-contactability-two-values",
            "Require Company Phoneable and Contact Emailable.",
            expected_contactability={"Company Phoneable", "Contact Emailable"},
        )

    def signal_category_only(self):
        self._check_global_chat(
            "signals-category-only",
            "Select intent category Artificial Intelligence.",
            required_columns={"intent_category"},
            expected_inclusions={"intent_category": {"Artificial Intelligence"}},
            expected_empty_columns={"intent_topic"},
        )

    def signal_topic_match(self):
        self._check_global_chat(
            "signals-topic-match",
            "Find companies with intent topic Large Language Models.",
            required_columns={"intent_category", "intent_topic"},
            expected_inclusions={
                "intent_category": {"Artificial Intelligence"},
                "intent_topic": {"Large Language Models"},
            },
        )

    def signal_value_match(self):
        self._check_global_chat(
            "signals-value-matches-topic",
            "Find companies researching retrieval augmented generation.",
            required_columns={"intent_category", "intent_topic"},
            expected_inclusions={
                "intent_category": {"Artificial Intelligence"},
                "intent_topic": {"Large Language Models"},
            },
        )

    def _check_signals_filter(
        self,
        scenario: str,
        user_input: str,
        expected_inclusions: dict[str, set[str]],
        expected_empty: set[str] | None = None,
    ):
        endpoint = "/global/signals_filter"
        request_body = {"user_input": user_input}
        with self.client.post(endpoint, json=request_body, catch_response=True, name=endpoint) as response:
            body = _response_json(response)
            _record_sample(scenario, endpoint, request_body, response.status_code, body)
            expected_columns = {"intent_category", "intent_topic"}
            if response.status_code != 200 or not isinstance(body, dict) or not expected_columns.issubset(body):
                response.failure(f"Unexpected signals response: {body}")
                return
            for column in expected_columns:
                value = body[column]
                if not isinstance(value, dict) or not isinstance(value.get("include"), list) or not isinstance(value.get("exclude"), list):
                    response.failure(f"Malformed {column} filter: {value}")
                    return
            for column, values in expected_inclusions.items():
                actual = set(body[column]["include"])
                if not values.issubset(actual):
                    response.failure(f"Expected {sorted(values)} in {column}; got {sorted(actual)}")
                    return
            for column in expected_empty or set():
                if body[column]["include"] or body[column]["exclude"]:
                    response.failure(f"Expected {column} to be empty; got {body[column]}")
                    return
            response.success()

    def signals_endpoint_category(self):
        self._check_signals_filter(
            "signals-endpoint-category-only",
            "Artificial Intelligence",
            {"intent_category": {"Artificial Intelligence"}},
            expected_empty={"intent_topic"},
        )

    def signals_endpoint_topic(self):
        self._check_signals_filter(
            "signals-endpoint-topic",
            "Show companies with intent topic Large Language Models",
            {
                "intent_category": {"Artificial Intelligence"},
                "intent_topic": {"Large Language Models"},
            },
        )

    def signals_endpoint_value(self):
        self._check_signals_filter(
            "signals-endpoint-value-maps-topic",
            "Show companies researching retrieval augmented generation",
            {
                "intent_category": {"Artificial Intelligence"},
                "intent_topic": {"Large Language Models"},
            },
        )

    def _check_industry_filter(self, scenario: str, user_input: str, expected_nonempty: set[str]):
        endpoint = "/global/industry_filter"
        request_body = {"user_input": user_input}
        with self.client.post(endpoint, json=request_body, catch_response=True, name=endpoint) as response:
            body = _response_json(response)
            expected = {"company_sector", "company_industry", "industry_keyword"}
            _record_sample(scenario, endpoint, request_body, response.status_code, body)
            shape_error = _assert_filter_object(body, expected)
            if response.status_code != 200 or shape_error:
                response.failure(f"Unexpected industry filter response: {body}")
            elif expected_nonempty and not any(body[column]["include"] for column in expected_nonempty):
                response.failure(f"Expected at least one non-empty include among {sorted(expected_nonempty)}: {body}")
            else:
                response.success()

    def _check_location_filter(self, scenario: str, user_input: str, expected_values: dict[str, str]):
        endpoint = "/global/location_filter"
        request_body = {"user_input": user_input}
        with self.client.post(endpoint, json=request_body, catch_response=True, name=endpoint) as response:
            body = _response_json(response)
            _record_sample(scenario, endpoint, request_body, response.status_code, body)
            filters = {item.get("column_name"): item for item in body if isinstance(item, dict)} if isinstance(body, list) else {}
            missing = set(expected_values) - set(filters)
            wrong = {column: filters[column].get("inclusion") for column, value in expected_values.items()
                     if column in filters and value not in filters[column].get("inclusion", [])}
            if response.status_code != 200 or missing or wrong:
                response.failure(f"Location response missing/wrong expected values (missing={sorted(missing)}, wrong={wrong}): {body}")
            else:
                response.success()

    def _check_jobtitle_suggestion(self, scenario: str, user_input: str, expected_mode: str):
        endpoint = "/global/jobtitle_suggestion"
        request_body = {"user_input": user_input}
        with self.client.post(endpoint, json=request_body, catch_response=True, name=endpoint) as response:
            body = _response_json(response)
            _record_sample(scenario, endpoint, request_body, response.status_code, body)
            expected = {"contact_job_title", "contact_job_level", "contact_job_function"}
            title = body.get("contact_job_title", {}) if isinstance(body, dict) else {}
            level = body.get("contact_job_level", {}) if isinstance(body, dict) else {}
            function = body.get("contact_job_function", {}) if isinstance(body, dict) else {}
            shape_error = _assert_filter_object(body, expected, allow_reasoning=True)
            if response.status_code != 200 or shape_error:
                response.failure(f"Unexpected job title response: {body}")
            elif expected_mode == "classified" and (not level.get("include") or not function.get("include") or title.get("include") or title.get("exclude")):
                response.failure(f"Expected level/function classification with no title filter: {body}")
            elif expected_mode == "fallback" and not title.get("include"):
                response.failure(f"Expected title fallback: {body}")
            else:
                response.success()

    def transcribe_endpoint(self, scenario: str = "transcribe-short-silence", duration_seconds: float = 0.1):
        endpoint = "/global/transcribe"
        request_data = {"audio": f"generated {duration_seconds}s silent WAV"}
        audio = io.BytesIO()
        with wave.open(audio, "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(16000)
            wav_file.writeframes(b"\x00\x00" * int(16000 * duration_seconds))
        with self.client.post(
            endpoint,
            files={"audio": (f"locust-silence-{duration_seconds}.wav", audio.getvalue(), "audio/wav")},
            catch_response=True,
            name=endpoint,
        ) as response:
            body = _response_json(response)
            _record_sample(scenario, endpoint, request_data, response.status_code, body)
            if response.status_code != 200 or not isinstance(body, dict) or body.get("success") is not True or not isinstance(body.get("text"), str):
                response.failure(f"Unexpected transcription response: {body}")
            else:
                response.success()

    def industry_filter_food(self):
        self._check_industry_filter("industry-food-beverage", "food & beverages", {"company_sector", "company_industry"})

    def industry_filter_keyword_fallback(self):
        self._check_industry_filter(
            "industry-unmatched-keyword",
            "specialized widget fabrication",
            {"company_sector", "company_industry", "industry_keyword"},
        )

    def industry_filter_technology(self):
        self._check_industry_filter("industry-technology", "software development companies", {"company_sector", "company_industry"})

    def location_filter_country(self):
        self._check_location_filter("location-country-only", "companies in United Kingdom", {"office_country": "United Kingdom"})

    def location_filter_state(self):
        self._check_location_filter("location-country-state", "companies in England", {"office_country": "United Kingdom", "office_state": "England"})

    def location_filter_city(self):
        self._check_location_filter("location-country-state-city", "offices in Bristol, England, United Kingdom", {
            "office_country": "United Kingdom", "office_state": "England", "office_city": "Bristol",
        })

    def jobtitle_suggestion_classified(self):
        self._check_jobtitle_suggestion("jobtitle-senior-data-engineer", "senior data engineer", "classified")

    def jobtitle_suggestion_fallback(self):
        self._check_jobtitle_suggestion("jobtitle-chief-rainmaker-fallback", "chief rainmaker", "fallback")

    def jobtitle_suggestion_function(self):
        self._check_jobtitle_suggestion("jobtitle-finance-director", "finance director", "classified")

    @task
    def full_api_scenario_suite(self):
        """Run every scenario once per virtual user, then remain idle for reporting."""
        if getattr(self, "_scenario_suite_complete", False):
            self.wait()
            return

        self._scenario_suite_complete = True
        scenarios = (
            self.company_and_contact_details,
            self.company_size_and_revenue,
            self.office_location_and_type,
            self.headquarters_location,
            self.contact_location,
            self.classified_job_role,
            self.fallback_job_title,
            self.food_and_beverage_activity,
            self.unmatched_business_activity,
            self.artificial_intelligence_industry_not_signal,
            self.contactability_company_email_only,
            self.contactability_contact_phone_only,
            self.contactability_two_explicit_values,
            self.signal_category_only,
            self.signal_topic_match,
            self.signal_value_match,
            self.signals_endpoint_category,
            self.signals_endpoint_topic,
            self.signals_endpoint_value,
            self.industry_filter_food,
            self.industry_filter_keyword_fallback,
            self.industry_filter_technology,
            self.location_filter_country,
            self.location_filter_state,
            self.location_filter_city,
            self.jobtitle_suggestion_classified,
            self.jobtitle_suggestion_fallback,
            self.jobtitle_suggestion_function,
            lambda: self.transcribe_endpoint("transcribe-short-silence", 0.1),
            lambda: self.transcribe_endpoint("transcribe-longer-silence", 0.3),
        )
        for run_scenario in scenarios:
            run_scenario()
        print(f"[locust] Completed all {len(scenarios)} API scenarios for virtual user {self.user_key}.")
