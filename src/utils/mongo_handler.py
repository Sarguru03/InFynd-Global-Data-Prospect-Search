from datetime import datetime, timezone
import logging
import os
import re
from typing import Any, Dict, List, Optional

from motor.motor_asyncio import AsyncIOMotorClient

logger = logging.getLogger("MongoHandler")


class MongoHandler:
    # For these filters, we always want "latest user intent wins".
    # Example: Active -> Inactive should replace prior value, not append both.
    REPLACE_ON_UPDATE_COLUMNS = {
        "companyliveflag",
        "tradingstatus",
        "commercialdelphiband",
        "financialstabilityscore",
        "intent_category",
        "intent_topic",
    }
    KEY_MIGRATION = {
        "sub_industry": "company_sub_industry",
        "company_sub_sector": "company_sub_industry",
        "industries": "company_industry",
        "sectors": "company_sector",
        "job_title": "contact_job_title",
        "company_name": "domain_name",
        "website_domain": "domain_name",
        "primary_phone": "company_primary_phone",
        "primary_email": "company_primary_email",
        "UKSIC07Code": "company_sic_label"
    }
    LOCATION_SCOPE_COLUMNS = {
        "office_country", "office_state", "office_city", "office_postcode",
        "hq_country", "hq_state", "hq_city",
        "contact_country", "contact_state", "contact_city",
    }
    SUPPRESSED_FILTER_COLUMNS = {
        "HighLevelSicCode",
        "UKSIC07Code_2",
        "marketable",
        "noOfContacts",
        "hiring_is_senior",
        "intent_score_range",
    }
    SIC_CODE_PREFIX_PATTERN = re.compile(r"^\s*\d{2,5}\s*[-–:]\s*")
    LOCATION_REPLACEMENT_TERMS = (
        "only",
        "just",
        "instead",
        "rather than",
        "replace",
        "switch to",
        "change to",
        "narrow",
        "those in",
        "ones in",
    )

    def __init__(self, uri: Optional[str] = None, db_name: Optional[str] = None):
        # Use env variables if not provided
        if uri is None:
            uri = os.getenv("AIMONGOURI")
        if db_name is None:
            db_name = os.getenv("DATABASENAME")
            
        self.client = AsyncIOMotorClient(uri)
        self.db = self.client[db_name]
        self.collection = self.db["conversations"]
        logger.info(f"Connected to MongoDB. DB: {db_name}")

    async def get_session(self, conv_id: str) -> Optional[Dict[str, Any]]:
        """
        Retrieve a conversation session by ID.
        """
        try:
            return await self.collection.find_one({"conv_id": conv_id})
        except Exception as e:
            logger.error(f"Error fetching session {conv_id}: {e}")
            return None

    async def update_session(
        self, 
        conv_id: str, 
        user_input: str, 
        ai_output: str, 
        new_filter_response: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Update the session with a new turn and merge new filters into current filters.
        Creates the session if it doesn't exist.
        Returns the updated merged filters.
        """
        session = await self.get_session(conv_id)
        current_filters = []
        if session:
            current_filters = session.get("current_filters", [])
        
        updated_filters = self._merge_filters(
            current_filters,
            new_filter_response,
            user_input=user_input
        )

        # Construct new history item
        new_turn = {
            "user_input": user_input,
            "ai_output": ai_output,
            "filter_response": new_filter_response, # Store what was generated this turn
            "timestamp": datetime.now(timezone.utc).isoformat()
        }

        try:
            # Upsert logic:
            # - $push adds to history
            # - $set updates filters and updated_at
            # - $setOnInsert sets created_at only on creation
            await self.collection.update_one(
                {"conv_id": conv_id},
                {
                    "$push": {"history": new_turn},
                    "$set": {"current_filters": updated_filters, "updated_at": datetime.now(timezone.utc)},
                    "$setOnInsert": {"created_at": datetime.now(timezone.utc)}
                },
                upsert=True
            )
            return updated_filters
        except Exception as e:
            logger.error(f"Error updating session {conv_id}: {e}")
            raise

    def _merge_filters(
        self,
        existing: List[Dict[str, Any]],
        new_items: List[Dict[str, Any]],
        user_input: str = ""
    ) -> List[Dict[str, Any]]:
        """
        Merge new filter items into the existing list, handling key migrations.
        """
        # 1. Normalize existing filters: migrate keys if found
        normalized_existing = []
        for item in existing:
            col = item.get("column_name")
            if col in self.SUPPRESSED_FILTER_COLUMNS:
                continue
            if col in self.KEY_MIGRATION:
                new_col = self.KEY_MIGRATION[col]
                item["column_name"] = new_col
                col = new_col
            self._normalize_filter_item_values(item)
            normalized_existing.append(item)

        # 2. Build map and lookup for merging
        merged_map = {item.get("column_name"): item for item in normalized_existing if item.get("column_name")}
        col_lookup = {str(col).lower(): col for col in merged_map.keys()}
        
        for item in new_items:
            col = item.get("column_name")
            if col in self.SUPPRESSED_FILTER_COLUMNS:
                continue
            # Migrate key in incoming item as well
            if col in self.KEY_MIGRATION:
                new_col = self.KEY_MIGRATION[col]
                item["column_name"] = new_col
                col = new_col
            self._normalize_filter_item_values(item)
                
            if col:
                normalized_col = str(col).lower()
                target_col = col_lookup.get(normalized_col, col)
                self._merge_single_filter_item(
                    merged_map,
                    item,
                    target_col,
                    user_input=user_input
                )
                # Keep lookup synced
                col_lookup[normalized_col] = target_col

        return list(merged_map.values())

    def _merge_single_filter_item(
        self,
        merged_map: Dict[str, Any],
        item: Dict[str, Any],
        col: str,
        user_input: str = ""
    ):
        """Merge a single filter item into the merged_map."""
        if self._should_replace_filter(col, item, user_input):
            # Replace entire filter block for latest intent.
            merged_map[col] = item
            return

        if col in merged_map:
            # Merge logic
            existing_item = merged_map[col]
            
            # Pre-cleanup: if we are adding new inclusions, remove them from existing exclusions
            if "inclusion" in item and isinstance(item["inclusion"], list):
                new_incs = set(item["inclusion"])
                if "exclusion" in existing_item and isinstance(existing_item["exclusion"], list):
                    existing_item["exclusion"] = [x for x in existing_item["exclusion"] if x not in new_incs]
                    
            # Pre-cleanup: if we are adding new exclusions, remove them from existing inclusions
            if "exclusion" in item and isinstance(item["exclusion"], list):
                new_excs = set(item["exclusion"])
                if "inclusion" in existing_item and isinstance(existing_item["inclusion"], list):
                    existing_item["inclusion"] = [x for x in existing_item["inclusion"] if x not in new_excs]
            
            # Handle List Types (Merge arrays)
            if "inclusion" in item or "exclusion" in item:
                self._merge_lists(existing_item, item, "inclusion")
                self._merge_lists(existing_item, item, "exclusion")
            
            # Handle Direct Values (Overwrite)
            self._update_non_list_values(existing_item, item)
        else:
            # New category, just add it
            merged_map[col] = item

    def _update_non_list_values(self, target: Dict[str, Any], source: Dict[str, Any]):
        """Update non-list values in target from source."""
        for k, v in source.items():
            if k not in ["column_name", "inclusion", "exclusion"]:
                target[k] = v

    def _merge_lists(self, target: Dict, source: Dict, key: str):
        if key in source:
            if key not in target:
                target[key] = source[key]
            else:
                # Append unique
                current_set = set(target[key])
                for val in source[key]:
                    if val not in current_set:
                        target[key].append(val)
                        current_set.add(val)

    def _should_replace_filter(self, col: str, item: Dict[str, Any], user_input: str) -> bool:
        """Return True when the incoming item should replace existing state."""
        normalized_col = str(col).lower()
        if normalized_col in {"intent_category", "intent_topic"}:
            explicit_signal_request = re.search(
                r"\b(?:signals?|intent|topics?|trends?|buying interest|purchase intent|market interest|"
                r"interested in|interest in|researching|research intent|tracking demand|demand for|"
                r"adoption signals?)\b",
                str(user_input or ""),
                re.IGNORECASE,
            )
            return bool(explicit_signal_request or self._has_active_filter_values(item))
        if normalized_col in self.REPLACE_ON_UPDATE_COLUMNS:
            return True

        if normalized_col not in self.LOCATION_SCOPE_COLUMNS:
            return False

        if not self._has_active_filter_values(item):
            return False

        normalized_input = str(user_input or "").lower()
        return any(term in normalized_input for term in self.LOCATION_REPLACEMENT_TERMS)

    def _has_active_filter_values(self, item: Dict[str, Any]) -> bool:
        """Ignore default empty filter objects emitted by the combine tool."""
        for key in ("inclusion", "exclusion"):
            value = item.get(key)
            if isinstance(value, list) and value:
                return True
            if isinstance(value, dict) and any(v is not None for v in value.values()):
                return True
        reasoning = item.get("reasoning")
        return isinstance(reasoning, list) and bool(reasoning)

    def _normalize_filter_item_values(self, item: Dict[str, Any]) -> None:
        """Normalize filter values that need storage/display cleanup."""
        if item.get("column_name") != "company_sic_label":
            return

        for key in ("inclusion", "exclusion"):
            values = item.get(key)
            if not isinstance(values, list):
                continue
            item[key] = [
                self.SIC_CODE_PREFIX_PATTERN.sub("", value).strip()
                if isinstance(value, str)
                else value
                for value in values
            ]
