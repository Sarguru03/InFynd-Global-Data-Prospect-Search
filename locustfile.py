"""Locust scenarios for InFynd Global MCP API route and filter coverage."""

from __future__ import annotations

import io
import itertools
import json
import os
import threading
import uuid
import wave
from pathlib import Path
from typing import Any

from locust import HttpUser, between, events, task
from locust.exception import StopUser


ACTIVE_FILTER_COLUMNS = {
    "office_country", "office_state", "office_county", "office_city", "office_postcode", "office_location_type",
    "hq_country", "hq_state", "hq_county", "hq_city",
    "contact_country", "contact_state", "contact_county", "contact_city",
    "company_employee_range", "company_revenue_range", "company_founding_year",
    "company_name", "website_url", "company_type", "company_sic_code", "company_primary_phone", "company_primary_email",
    "contact_full_name", "contact_job_title", "contact_job_function", "contact_job_level",
    "contactability", "company_sector", "company_industry", "industry_keyword",
    "intent_category", "intent_topic", "Products_&_services",
}
_UNSET = object()

_sample_lock = threading.Lock()
_sample_names: set[str] = set()
_sample_outputs: list[dict[str, Any]] = []
_user_sequence = itertools.count()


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
        api_key = os.getenv("API_KEYS", "INF_AI_zJWUJGl5EWBTczLZS2uazvc3wT4l0iIjqopsNN8NpCM").strip()
        if not api_key:
            raise StopUser(
                "API_KEYS is not set. Export the same INF_AI-prefixed value configured in the API's API_KEYS."
            )
        if not api_key.startswith("INF_AI"):
            raise StopUser(
                "API_KEY must start with INF_AI to match the API's API_KEYS validation."
            )
        self.api_key = api_key
        self.client.headers.update({"X-API-Key": api_key})
        self.user_key = uuid.uuid4().hex[:12]
        self.user_index = next(_user_sequence)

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
        expected_products_services: Any = _UNSET,
        assert_no_active_filters: bool = False,
        conv_id: str | None = None,
        request_name: str | None = None,
    ):
        endpoint = "/global/global_chat"
        request_body = {
            "user_input": user_input,
            "conv_id": conv_id or f"locust-{self.user_key}-{scenario}",
        }
        with self.client.post(endpoint, json=request_body, catch_response=True, name=request_name or endpoint) as response:
            body = _response_json(response)
            _record_sample(scenario, endpoint, request_body, response.status_code, body)

            if response.status_code != 200:
                response.failure(f"HTTP {response.status_code}: {body}")
                return
            if not isinstance(body, dict) or not isinstance(body.get("filter_response"), list):
                response.failure("Response is missing the filter_response list")
                return

            conversation = body.get("conversation_response")
            if not isinstance(conversation, list) or not conversation or not isinstance(conversation[0], dict):
                response.failure(f"Response is missing a conversation_response object: {body}")
                return
            conversation_item = conversation[0]
            if not isinstance(conversation_item.get("content1"), str) or not isinstance(conversation_item.get("followUpQuestion"), str):
                response.failure(f"Conversation output is missing its string fields: {conversation_item}")
                return
            if "platform" in conversation_item:
                response.failure("conversation_response must not include platform")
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

            if expected_products_services is not _UNSET:
                actual_category = filters.get("Products_&_services", {}).get("value")
                if actual_category != expected_products_services:
                    response.failure(
                        "Unexpected Products_&_services value: "
                        f"expected {expected_products_services!r}, got {actual_category!r}"
                    )
                    return

            if assert_no_active_filters:
                for column, item in filters.items():
                    if column == "Products_&_services":
                        if item.get("value") is not None:
                            response.failure(f"Expected Products_&_services to be null; got {item}")
                            return
                    elif item.get("inclusion") or item.get("exclusion"):
                        response.failure(f"Expected no active filters for an unrelated/greeting input; got {column}: {item}")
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
                "company_name", "website_url", "company_type", "company_primary_email", "company_primary_phone", "contact_full_name",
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

    def full_input_many_filter_types(self):
        self._check_global_chat(
            "global-chat-full-input-multiple-filter-types",
            "Find private limited software companies called Northstar Metrics at northstar.example, with 51 to 200 employees, "
            "annual revenue from 11 million to 100 million, founded between 2004 and 2009, offices in Bristol, England, "
            "United Kingdom, headquartered in Edinburgh, contacts in Cardiff, senior operations directors named Alice Example, "
            "SIC code 62020, product-based, Company Emailable, and researching large language models.",
            required_columns={
                "company_name", "website_url", "company_type", "company_employee_range", "company_revenue_range",
                "company_founding_year", "office_country", "office_city", "hq_city", "contact_city", "contact_full_name",
                "contact_job_level", "contact_job_function", "company_sic_code", "intent_category", "intent_topic",
            },
            expected_contactability={"Company Emailable"},
        )

    def company_founding_year_range_and_exclusion(self):
        self._check_global_chat(
            "global-chat-founding-year-range-exclusion",
            "Find companies founded between 2004 and 2009, but exclude companies founded in 2006.",
            required_columns={"company_founding_year"},
            expected_contactability=set(),
        )

    def office_location_exclusion_and_location_type(self):
        self._check_global_chat(
            "global-chat-location-exclusion-and-type",
            "Find branch offices in Oxfordshire, United Kingdom, excluding Kent.",
            required_columns={"office_county", "office_location_type"},
            expected_contactability=set(),
        )

    def location_scope_and_multiple_inclusions(self):
        self._check_global_chat(
            "global-chat-multiple-location-scopes",
            "Find companies with offices in Bristol and Manchester, headquartered in Edinburgh, with contacts based in Cardiff.",
            required_columns={"office_city", "hq_city", "contact_city"},
            expected_contactability=set(),
        )

    def mixed_company_and_people_contactability(self):
        self._check_global_chat(
            "global-chat-contactability-company-and-people",
            "Find contacts with a phone number and companies with an email address.",
            expected_contactability={"Company Emailable"},
        )

    def sic_code_and_description(self):
        self._check_global_chat(
            "global-chat-sic-code-and-description",
            "Find companies with SIC code 62020, Information technology consultancy activities.",
            required_columns={"company_sic_code"},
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

    def product_business_model(self):
        self._check_global_chat(
            "products-services-product-only",
            "Find product-based companies.",
            expected_products_services="Product",
            expected_contactability=set(),
        )

    def services_business_model(self):
        self._check_global_chat(
            "products-services-services-only",
            "Find service-based companies.",
            expected_products_services="Services",
            expected_contactability=set(),
        )

    def solutions_business_model(self):
        self._check_global_chat(
            "products-services-solutions-only",
            "Find solutions-based companies.",
            expected_products_services="Solutions",
            expected_contactability=set(),
        )

    def professional_services_is_not_business_model(self):
        self._check_global_chat(
            "professional-services-category-null",
            "Find professional services companies.",
            expected_products_services=None,
            expected_contactability=set(),
        )

    def greeting_has_no_filters(self):
        self._check_global_chat(
            "global-chat-greeting-no-tools",
            "Hi",
            expected_contactability=set(),
            assert_no_active_filters=True,
        )

    def unrelated_request_has_no_filters(self):
        self._check_global_chat(
            "global-chat-unrelated-no-tools",
            "Explain photosynthesis.",
            expected_contactability=set(),
            assert_no_active_filters=True,
        )

    def chat_session_persists_and_refines_filters(self):
        conv_id = f"locust-{self.user_key}-chat-session-persistence"
        self._check_global_chat(
            "global-chat-session-persistence-first-turn",
            "Find food and beverage companies in London, England, United Kingdom.",
            required_columns={"company_sector", "company_industry", "office_city"},
            expected_contactability=set(),
            conv_id=conv_id,
        )
        self._check_global_chat(
            "global-chat-session-persistence-follow-up",
            "Only include businesses in Manchester, England, United Kingdom.",
            required_columns={"company_sector", "company_industry", "office_city"},
            expected_inclusions={"office_city": {"Manchester"}},
            expected_contactability=set(),
            conv_id=conv_id,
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

    def _check_invalid_input(self, scenario: str, endpoint: str, payload: dict[str, Any], expected_status: int = 422):
        with self.client.post(endpoint, json=payload, catch_response=True, name=f"validation: {endpoint}") as response:
            body = _response_json(response)
            _record_sample(scenario, endpoint, payload, response.status_code, body)
            if response.status_code != expected_status:
                response.failure(f"Expected HTTP {expected_status}, got {response.status_code}: {body}")
            else:
                response.success()

    def validation_missing_required_fields(self):
        self._check_invalid_input("validation-missing-user-input", "/global/location_filter", {})

    def validation_wrong_field_type(self):
        self._check_invalid_input("validation-wrong-user-input-type", "/global/industry_filter", {"user_input": ["software"]})

    def validation_chat_missing_conv_id(self):
        self._check_invalid_input(
            "validation-chat-missing-conv-id", "/global/global_chat", {"user_input": "Find software companies"}, 400,
        )

    def validation_invalid_api_key(self):
        endpoint = "/global/location_filter"
        request_body = {"user_input": "companies in London"}
        self._check_auth_failure(
            "authentication-invalid-api-key", endpoint, request_body, "INVALID-LOCUST-KEY",
        )

    def _check_auth_failure(self, scenario: str, endpoint: str, request_body: dict[str, Any], api_key: str):
        # Temporarily remove the user's valid default header so these checks
        # exercise missing/invalid credentials rather than header precedence.
        valid_key = self.client.headers.pop("X-API-Key", None)
        try:
            with self.client.post(
                endpoint,
                json=request_body,
                headers={"X-API-Key": api_key},
                catch_response=True,
                name=f"authentication: {scenario}",
            ) as response:
                body = _response_json(response)
                _record_sample(scenario, endpoint, request_body, response.status_code, body)
                if response.status_code != 401:
                    response.failure(f"Expected HTTP 401, got {response.status_code}: {body}")
                else:
                    response.success()
        finally:
            if valid_key is not None:
                self.client.headers["X-API-Key"] = valid_key

    def authentication_missing_api_key(self):
        endpoint = "/global/location_filter"
        request_body = {"user_input": "companies in London"}
        self._check_auth_failure("authentication-missing-api-key", endpoint, request_body, "")

    def authentication_docs_require_key(self):
        for endpoint in ("/docs", "/redoc", "/openapi.json"):
            self._check_auth_failure(
                f"authentication-docs-{endpoint.lstrip('/')}", endpoint, {}, "INVALID-LOCUST-KEY",
            )

    def validation_empty_user_input(self):
        for endpoint in ("/global/industry_filter", "/global/location_filter", "/global/jobtitle_suggestion", "/global/signals_filter"):
            self._check_invalid_input(
                f"validation-empty-user-input-{endpoint.rsplit('/', 1)[-1]}",
                endpoint,
                {"user_input": "   "},
                400,
            )

    def validation_transcribe_empty_file(self):
        endpoint = "/global/transcribe"
        request_body = {"audio": "empty WAV upload"}
        with self.client.post(
            endpoint,
            files={"audio": ("empty.wav", b"", "audio/wav")},
            catch_response=True,
            name="validation: empty audio upload",
        ) as response:
            body = _response_json(response)
            _record_sample("validation-empty-audio-upload", endpoint, request_body, response.status_code, body)
            if response.status_code != 200 or not isinstance(body, dict) or body.get("success") is not False:
                response.failure(f"Expected handled transcription failure response, got HTTP {response.status_code}: {body}")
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

    def _check_location_filters(
        self,
        scenario: str,
        user_input: str,
        expected_inclusions: dict[str, set[str]] | None = None,
        expected_exclusions: dict[str, set[str]] | None = None,
        expected_empty: set[str] | None = None,
    ):
        endpoint = "/global/location_filter"
        request_body = {"user_input": user_input}
        with self.client.post(endpoint, json=request_body, catch_response=True, name=endpoint) as response:
            body = _response_json(response)
            _record_sample(scenario, endpoint, request_body, response.status_code, body)
            filters = {item.get("column_name"): item for item in body if isinstance(item, dict)} if isinstance(body, list) else {}
            expected_columns = set(expected_inclusions or {}) | set(expected_exclusions or {}) | set(expected_empty or set())
            missing = expected_columns - set(filters)
            if response.status_code != 200 or missing:
                response.failure(f"Expected location filters {sorted(expected_columns)}; missing={sorted(missing)} body={body}")
                return
            for column, values in (expected_inclusions or {}).items():
                actual = set(filters[column].get("inclusion", []))
                if not values.issubset(actual):
                    response.failure(f"Expected inclusion {sorted(values)} in {column}; got {sorted(actual)}")
                    return
            for column, values in (expected_exclusions or {}).items():
                actual = set(filters[column].get("exclusion", []))
                if not values.issubset(actual):
                    response.failure(f"Expected exclusion {sorted(values)} in {column}; got {sorted(actual)}")
                    return
            for column in expected_empty or set():
                if filters[column].get("inclusion") or filters[column].get("exclusion"):
                    response.failure(f"Expected {column} to stay empty; got {filters[column]}")
                    return
            response.success()

    def _check_location_direct_vs_chat(
        self,
        scenario: str,
        user_input: str,
        expected_inclusions: dict[str, set[str]],
        expected_exclusions: dict[str, set[str]] | None = None,
        expected_empty: set[str] | None = None,
    ):
        # Use a fresh conversation so persisted filters cannot mask scope errors.
        self._check_location_filters(
            f"{scenario}-direct",
            user_input,
            expected_inclusions=expected_inclusions,
            expected_exclusions=expected_exclusions,
            expected_empty=expected_empty,
        )
        self._check_global_chat(
            f"{scenario}-global-chat",
            user_input,
            required_columns=set(expected_inclusions) | set(expected_exclusions or {}),
            expected_inclusions=expected_inclusions,
            expected_contactability=set(),
            expected_empty_columns=expected_empty,
            conv_id=f"locust-{self.user_key}-{scenario}",
        )

    def _compare_location_pair(self, scenario: str, user_input: str, expected_values: dict[str, str], reverse_order: bool):
        """Send the same location query through the direct route and global chat."""
        conv_id = f"locust-{self.user_key}-location-compare-{scenario}"

        def direct_request():
            endpoint = "/global/location_filter"
            request_body = {"user_input": user_input}
            request_name = "location_compare: direct"
            with self.client.post(endpoint, json=request_body, catch_response=True, name=request_name) as response:
                body = _response_json(response)
                _record_sample(f"{scenario}-direct", endpoint, request_body, response.status_code, body)
                filters = {item.get("column_name"): item for item in body if isinstance(item, dict)} if isinstance(body, list) else {}
                wrong = {
                    column: filters.get(column, {}).get("inclusion", [])
                    for column, value in expected_values.items()
                    if value not in filters.get(column, {}).get("inclusion", [])
                }
                if response.status_code != 200 or wrong:
                    response.failure(f"Direct location response did not match {expected_values}: {body}")
                else:
                    response.success()

        def chat_request():
            self._check_global_chat(
                f"{scenario}-chat",
                user_input,
                required_columns=set(expected_values),
                expected_inclusions={column: {value} for column, value in expected_values.items()},
                expected_contactability=set(),
                conv_id=conv_id,
                request_name="location_compare: global_chat",
            )

        # Alternate request order across users/cases to reduce order bias.
        if reverse_order:
            chat_request()
            direct_request()
        else:
            direct_request()
            chat_request()

    def location_comparison_suite(self):
        cases = (
            ("country", "Find companies with offices in United Kingdom.", {"office_country": "United Kingdom"}),
            ("state", "Find companies with offices in England.", {
                "office_country": "United Kingdom", "office_state": "England",
            }),
            ("city", "Find offices in Bristol, England, United Kingdom.", {
                "office_country": "United Kingdom", "office_state": "England", "office_city": "Bristol",
            }),
        )
        for index, (scenario, user_input, expected_values) in enumerate(cases):
            self._compare_location_pair(
                scenario,
                user_input,
                expected_values,
                reverse_order=(self.user_index + index) % 2 == 1,
            )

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
        self._check_industry_filter(
            "industry-technology",
            "software development companies",
            {"company_sector", "company_industry", "industry_keyword"},
        )

    def location_filter_country(self):
        self._check_location_filter("location-country-only", "companies in United Kingdom", {"office_country": "United Kingdom"})

    def location_filter_state(self):
        self._check_location_filter("location-country-state", "companies in England", {"office_country": "United Kingdom", "office_state": "England"})

    def location_filter_city(self):
        self._check_location_filter("location-country-state-city", "offices in Bristol, England, United Kingdom", {
            "office_country": "United Kingdom", "office_state": "England", "office_city": "Bristol",
        })

    def location_filter_regex_postcode(self):
        self._check_location_filters(
            "location-postcode-regex-input",
            "Find offices at postcode BS1 4ST.",
            expected_inclusions={"office_postcode": {"BS1 4ST"}},
        )

    def location_filter_supported_site_types(self):
        self._check_location_filters(
            "location-site-type-values",
            "Find single-site companies and branch offices.",
            expected_inclusions={"office_location_type": {"Single Site", "Branch"}},
        )

    def location_filter_head_office_type(self):
        self._check_location_filters(
            "location-head-office-type",
            "Find companies with a head office in Edinburgh, Scotland, United Kingdom.",
            expected_inclusions={
                "office_location_type": {"Head Office"},
                "office_city": {"Edinburgh"},
                "office_state": {"Scotland"},
                "office_country": {"United Kingdom"},
            },
        )

    def location_filter_alias_and_case_normalization(self):
        self._check_location_filters(
            "location-uk-alias-normalization",
            "Find companies in UK.",
            expected_inclusions={"office_country": {"United Kingdom"}},
        )

    def location_filter_exclusion_polarity(self):
        self._check_location_filters(
            "location-excluded-city",
            "Find companies in England, excluding Bristol.",
            expected_inclusions={"office_country": {"United Kingdom"}, "office_state": {"England"}},
            expected_exclusions={"office_city": {"Bristol"}},
        )

    def location_filter_scope_separation(self):
        self._check_location_direct_vs_chat(
            "location-hq-contact-scope-separation",
            "Find companies headquartered in Edinburgh, with contacts based in Cardiff.",
            expected_inclusions={"hq_city": {"Edinburgh"}, "contact_city": {"Cardiff"}},
            expected_empty={"office_city"},
        )

    def location_filter_county_and_exclusion_scope(self):
        self._check_location_direct_vs_chat(
            "location-county-inclusion-and-exclusion",
            "Find companies in Oxfordshire, United Kingdom, excluding Kent.",
            expected_inclusions={"office_country": {"United Kingdom"}, "office_county": {"Oxfordshire"}},
            expected_exclusions={"office_county": {"Kent"}},
        )

    def location_filter_postcode_and_location_type(self):
        self._check_location_direct_vs_chat(
            "location-postcode-and-branch-type",
            "Find branch offices at postcode BS1 4ST.",
            expected_inclusions={"office_postcode": {"BS1 4ST"}, "office_location_type": {"Branch"}},
        )

    def jobtitle_suggestion_classified(self):
        self._check_jobtitle_suggestion("jobtitle-senior-data-engineer", "senior data engineer", "classified")

    def jobtitle_suggestion_fallback(self):
        self._check_jobtitle_suggestion("jobtitle-widget-wrangler-fallback", "widget wrangler", "fallback")

    def jobtitle_suggestion_function(self):
        self._check_jobtitle_suggestion("jobtitle-finance-director", "finance director", "classified")

    @task
    def full_api_scenario_suite(self):
        """Run the selected endpoint/chat scenario suite once per virtual user."""
        if getattr(self, "_scenario_suite_complete", False):
            self.wait()
            return

        self._scenario_suite_complete = True
        chat_scenarios = (
            self.company_and_contact_details,
            self.company_size_and_revenue,
            self.full_input_many_filter_types,
            self.company_founding_year_range_and_exclusion,
            self.office_location_exclusion_and_location_type,
            self.location_scope_and_multiple_inclusions,
            self.mixed_company_and_people_contactability,
            self.sic_code_and_description,
            self.office_location_and_type,
            self.headquarters_location,
            self.contact_location,
            self.classified_job_role,
            self.fallback_job_title,
            self.food_and_beverage_activity,
            self.unmatched_business_activity,
            self.artificial_intelligence_industry_not_signal,
            self.product_business_model,
            self.services_business_model,
            self.solutions_business_model,
            self.professional_services_is_not_business_model,
            self.contactability_company_email_only,
            self.contactability_contact_phone_only,
            self.contactability_two_explicit_values,
            self.signal_category_only,
            self.signal_topic_match,
            self.signal_value_match,
            self.greeting_has_no_filters,
            self.unrelated_request_has_no_filters,
            self.chat_session_persists_and_refines_filters,
        )
        stateless_api_scenarios = (
            self.signals_endpoint_category,
            self.signals_endpoint_topic,
            self.signals_endpoint_value,
            self.industry_filter_food,
            self.industry_filter_keyword_fallback,
            self.industry_filter_technology,
            self.location_filter_country,
            self.location_filter_state,
            self.location_filter_city,
            self.location_filter_regex_postcode,
            self.location_filter_supported_site_types,
            self.location_filter_head_office_type,
            self.location_filter_alias_and_case_normalization,
            self.location_filter_exclusion_polarity,
            self.location_filter_scope_separation,
            self.location_filter_county_and_exclusion_scope,
            self.location_filter_postcode_and_location_type,
            self.jobtitle_suggestion_classified,
            self.jobtitle_suggestion_fallback,
            self.jobtitle_suggestion_function,
            self.validation_missing_required_fields,
            self.validation_wrong_field_type,
            self.validation_chat_missing_conv_id,
            self.validation_invalid_api_key,
            self.authentication_missing_api_key,
            self.authentication_docs_require_key,
            self.validation_empty_user_input,
            self.validation_transcribe_empty_file,
            lambda: self.transcribe_endpoint("transcribe-short-silence", 0.1),
            lambda: self.transcribe_endpoint("transcribe-longer-silence", 0.3),
        )
        mode = os.getenv("LOCUST_MODE", "all").strip().casefold()
        if mode == "chat":
            scenarios = (chat_scenarios[self.user_index % len(chat_scenarios)],)
        elif mode == "stateless":
            scenarios = stateless_api_scenarios
        elif mode == "jobtitle":
            scenarios = (
                self.jobtitle_suggestion_classified,
                self.jobtitle_suggestion_fallback,
                self.jobtitle_suggestion_function,
            )
        elif mode == "location_compare":
            scenarios = (self.location_comparison_suite,)
        else:
            scenarios = chat_scenarios + stateless_api_scenarios

        for run_scenario in scenarios:
            run_scenario()
        print(f"[locust] Completed {mode} suite ({len(scenarios)} scenarios) for virtual user {self.user_key}.")
