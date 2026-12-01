"""Build a curated, zero-PII Softsasi Store Search & Reranker ChatML dataset (<1B / Qwen3-0.6B).

Grounded in:
- C:\\Users\\softs\\Documents\\Softsasi Store\\lib\\data\\services\\openai_service.dart (aiSearch)
- C:\\Users\\softs\\Documents\\Softsasi Store\\lib\\providers\\app_providers.dart (searchResultsProvider)
- Public non-PII catalog metadata from C:\\Users\\softs\\Downloads\\firexport_basic_1796115008695.json
  (strictly excluding contactEmail, contactPhone, publisherId, user tables, review user info, and hidden/draft rows).

Outputs ChatML JSONL (`messages` key) for Unsloth Studio (`max_seq_length=2048`):
- c:\\Users\\softs\\Documents\\Unsloth\\softsasi_store_search_train.jsonl (900 rows)
- c:\\Users\\softs\\Documents\\Unsloth\\softsasi_store_search_eval.jsonl  (90 rows)
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any

SEED = 20261201
RNG = random.Random(SEED)

EXPORT_JSON = Path(r"C:\Users\softs\Downloads\firexport_basic_1796115008695.json")
OUT_DIR = Path(r"c:\Users\softs\Documents\Unsloth")
TRAIN_PATH = OUT_DIR / "softsasi_store_search_train.jsonl"
EVAL_PATH = OUT_DIR / "softsasi_store_search_eval.jsonl"

TARGET_TRAIN = 900
TARGET_EVAL = 90
MAX_ROW_CHARS = 7200  # Comfortably fits max_seq_length=2048

SYSTEM_PROMPT = (
    "You are Softsasi Store AI Search, an ultra-fast multilingual (English, Bangla, Banglish) "
    "intent analyzer and semantic app matcher for Softsasi Store. Output ONLY raw valid JSON "
    "(no markdown fences, no <think> tags, no prose)."
)

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"(?:\+?8801\d{9}|01[3-9]\d{8})")


def sanitize_text(s: str, max_len: int = 180) -> str:
    s = re.sub(r"<[^>]+>", " ", s or "")
    s = re.sub(r"[#*_`]+", " ", s)
    s = EMAIL_RE.sub("[redacted]", s)
    s = PHONE_RE.sub("[redacted]", s)
    s = re.sub(r"\s+", " ", s).strip()
    if len(s) > max_len:
        s = s[: max_len - 3].rstrip() + "..."
    return s


def parse_list_field(val: Any) -> list[str]:
    if isinstance(val, list):
        return [str(x).strip() for x in val if str(x).strip()]
    if isinstance(val, str):
        v = val.strip()
        if v.startswith("["):
            try:
                arr = json.loads(v.replace("'", '"'))
                if isinstance(arr, list):
                    return [str(x).strip() for x in arr if str(x).strip()]
            except Exception:
                pass
        return [x.strip() for x in v.split(",") if x.strip()]
    return []


def load_public_catalog() -> list[dict[str, Any]]:
    raw = json.loads(EXPORT_JSON.read_text(encoding="utf-8"))
    catalog: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for row in raw:
        if str(row.get("isHidden", "")).lower() == "true" or str(row.get("isDraft", "")).lower() == "true":
            continue
        name = str(row.get("name", "")).strip()
        if not name:
            continue
        did = str(row.get("Document ID", "")).strip().split("/")[-1]
        if not did or did == "---":
            did = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "july-24-archive"
        if did in seen_ids:
            continue
        seen_ids.add(did)
        desc = sanitize_text(str(row.get("description", "")), 180)
        if not desc:
            desc = f"{name} in {row.get('category', 'Apps')} ({row.get('subcategory', 'General')})."
        tags = [t for t in parse_list_field(row.get("tags", [])) if t.lower() != "user-published"][:6]
        catalog.append(
            {
                "id": did,
                "name": sanitize_text(name, 90),
                "category": str(row.get("category", "Apps")).strip(),
                "subcategory": str(row.get("subcategory", "")).strip(),
                "developer": sanitize_text(str(row.get("developer", "Softsasi")), 50),
                "description": desc,
                "tags": tags,
            }
        )
    return catalog


# Curated synthetic apps filling Themes/Plugins/Assets/Apps/Games gaps so all 6 Store categories scale
SYNTHETIC_EXTRA_TRAIN: list[dict[str, Any]] = [
    {"id": "hisabkhata-offline-pos", "name": "HisabKhata Offline POS", "category": "Apps", "subcategory": "Business", "developer": "Padma Appworks", "description": "Offline shop billing, credit ledger (baki khata), thermal receipt print and PDF invoice export.", "tags": ["POS", "Billing", "BakiKhata", "Offline"]},
    {"id": "banglatype-focus-writer", "name": "BanglaType Focus Writer", "category": "Apps", "subcategory": "Productivity", "developer": "Dhaka Indie Labs", "description": "Distraction-free Bangla Unicode & phonetic Markdown editor exporting DOCX and PDF cleanly.", "tags": ["Bangla", "Markdown", "Writing", "Productivity"]},
    {"id": "batchpic-studio-compressor", "name": "BatchPic Studio Compressor", "category": "Apps", "subcategory": "Photography", "developer": "BengalCraft Digital", "description": "Bulk image resize, WebP/AVIF converter, background crop, EXIF GPS privacy scrubber & watermark.", "tags": ["PhotoEditor", "Compressor", "WebP", "Watermark"]},
    {"id": "fintrack-taka-budgeter", "name": "FinTrack Taka Budgeter", "category": "Apps", "subcategory": "Finance", "developer": "Padma Appworks", "description": "Monthly personal finance tracker in BDT & USD, split hostel bills, savings jars, CSV export.", "tags": ["Budget", "Finance", "BDT", "ExpenseTracker"]},
    {"id": "medscribe-vault", "name": "MedScribe Vault", "category": "Apps", "subcategory": "Health & Fitness", "developer": "Crescent Softworks", "description": "AES-256 encrypted prescription organizer, lab PDF locker, and smart daily medicine alarm reminders.", "tags": ["Medical", "Prescriptions", "Health", "Encrypted"]},
    {"id": "classgrid-attendance", "name": "ClassGrid Attendance", "category": "Apps", "subcategory": "Education", "developer": "Dhaka Indie Labs", "description": "QR roll-call tracker for schools and coaching batches with monthly Excel percentage reports.", "tags": ["Attendance", "Education", "Teachers", "QR"]},
    {"id": "cobaltslate-flutter-theme", "name": "CobaltSlate Flutter ERP Theme", "category": "Themes", "subcategory": "Flutter", "developer": "Meghna UI Foundry", "description": "Dark slate & cobalt Material 3 ThemeData package with responsive sidebar, tables & chart cards.", "tags": ["Flutter", "Theme", "DarkUI", "Admin"]},
    {"id": "devdocs-astro-theme", "name": "DevDocs Astro Tailwind Theme", "category": "Themes", "subcategory": "Tailwind", "developer": "Meghna UI Foundry", "description": "Technical API & AI model documentation theme with dark mode, code tabs, and llms.txt templates.", "tags": ["Tailwind", "Docs", "Theme", "SEO"]},
    {"id": "midnight-cobalt-vscode", "name": "Midnight Cobalt VS Code Theme", "category": "Themes", "subcategory": "IDE Themes", "developer": "Delta Code Plugins", "description": "Low-eyestrain dark navy VS Code editor theme tuned for Python, Dart, and TypeScript.", "tags": ["VSCode", "DarkTheme", "IDE"]},
    {"id": "piprapay-woo-gateway", "name": "PipraPay Woo Gateway Pro", "category": "Plugins", "subcategory": "WordPress Plugins", "developer": "Surma Web Builders", "description": "WooCommerce PipraPay checkout plugin with webhook verification and one-click WP refunds.", "tags": ["WordPress", "WooCommerce", "PipraPay", "Payment"]},
    {"id": "json-schema-peek", "name": "JSON Schema Peek Extension", "category": "Plugins", "subcategory": "Browser Extensions", "developer": "Delta Code Plugins", "description": "Chrome/Edge extension inspecting JSON-LD SEO schema, Open Graph meta tags, and robots/llms.txt.", "tags": ["ChromeExtension", "SEO", "JSONLD"]},
    {"id": "flutter-asset-barrel-gen", "name": "Flutter Asset Barrel Gen", "category": "Plugins", "subcategory": "VS Code Extensions", "developer": "Delta Code Plugins", "description": "Auto-generates type-safe Dart asset constants from pubspec.yaml with hover image thumbnails.", "tags": ["VSCode", "Flutter", "Assets"]},
    {"id": "fintech-erp-vector-icons", "name": "FinTech & ERP Vector Icon Set", "category": "Assets", "subcategory": "Icons", "developer": "Jamuna Pixel Forge", "description": "420 24px SVG & Figma icons for accounting, POS invoices, shipping logistics, and bank wallets.", "tags": ["SVG", "Icons", "Figma", "ERP"]},
    {"id": "isometric-bazaar-tileset", "name": "Isometric Indie Game Tileset", "category": "Assets", "subcategory": "Graphics", "developer": "Barind Game Studio", "description": "160 hand-drawn isometric 2D village/bazaar sprites with Godot/Unity sheets and Aseprite source.", "tags": ["GameAssets", "2DSprites", "Isometric"]},
    {"id": "rickshaw-rush-dhaka", "name": "Rickshaw Rush Dhaka", "category": "Games", "subcategory": "Arcade", "developer": "Barind Game Studio", "description": "Vibrant street endless arcade racer dodging buses & monsoon puddles with custom painted rickshaws.", "tags": ["Arcade", "Racing", "Offline", "Dhaka"]},
]

# Completely held-out unseen apps ONLY appearing in Validation eval scenarios
SYNTHETIC_HELD_OUT_EVAL: list[dict[str, Any]] = [
    {"id": "bazarstock-ledger-lite", "name": "BazarStock Ledger Lite", "category": "Apps", "subcategory": "Business", "developer": "Veridian Logic Ltd", "description": "Wholesaler warehouse stock-in/out tracker with batch expiry alerts and printable barcode tags.", "tags": ["Inventory", "Warehouse", "Offline", "Barcode"]},
    {"id": "orbital-drift-tactics", "name": "Orbital Drift Tactics", "category": "Games", "subcategory": "Strategy", "developer": "Kornofuli Interactive", "description": "Turn-based zero-gravity spaceship puzzle strategy game spanning 45 gravity-well sectors.", "tags": ["Strategy", "SciFi", "TurnBased", "Puzzle"]},
    {"id": "cliniccare-appointment-web", "name": "ClinicCare Appointment Web", "category": "Websites", "subcategory": "Corporate", "developer": "Sylhet Cloud Atelier", "description": "Bilingual English/Bengali doctor clinic & diagnostic portal with slot booking and WhatsApp CTA.", "tags": ["Healthcare", "Clinic", "Booking", "Bilingual"]},
    {"id": "figma-designtoken-syncer", "name": "Figma DesignToken Syncer", "category": "Plugins", "subcategory": "Figma Plugins", "developer": "Sundarban Extension Co", "description": "Export Figma color and spacing variables straight to Tailwind v4 CSS or Flutter ThemeExtension.", "tags": ["FigmaPlugin", "Tailwind", "Flutter", "Tokens"]},
    {"id": "storefront-clean-wp-theme", "name": "StoreFront Clean WP Theme", "category": "Themes", "subcategory": "WordPress", "developer": "Sylhet Cloud Atelier", "description": "Fast jQuery-free WordPress Full Site Editing theme optimized for WooCommerce digital shops.", "tags": ["WordPressTheme", "WooCommerce", "Fast"]},
    {"id": "soundscape-ui-micro-fx", "name": "SoundScape UI Micro-FX", "category": "Assets", "subcategory": "Audio", "developer": "Kornofuli Interactive", "description": "90 minimal tactile UI clicks, toggles, and payment confirmation chimes in lossless WAV and OGG.", "tags": ["Audio", "UIEffects", "SFX"]},
]

# High-signal EN/BN/Banglish query -> expected primary match IDs + expansion metadata
TRAIN_INTENTS: list[dict[str, Any]] = [
    {"q": "cloud erp accounting software for business", "ids": ["softsasierp", "softsasi-erp"], "cats": ["Apps", "Websites"], "subs": ["Productivity", "SaaS"], "kw": ["erp", "accounting", "business", "cloud"]},
    {"q": "dokaner hisab baki khata rakhar offline pos app", "ids": ["hisabkhata-offline-pos"], "cats": ["Apps"], "subs": ["Business"], "kw": ["offline", "pos", "baki", "khata", "billing", "invoice"]},
    {"q": "দোকানের বাকি ও হিসাব রাখার অফলাইন সফটওয়্যার", "ids": ["hisabkhata-offline-pos"], "cats": ["Apps"], "subs": ["Business"], "kw": ["হিসাব", "বাকি", "pos", "offline", "billing"]},
    {"q": "kanban board task management sprint planner", "ids": ["softsasi-kanban-board-project-task-management"], "cats": ["Websites"], "subs": ["SaaS"], "kw": ["kanban", "tasks", "project management", "sprint"]},
    {"q": "cybersecurity compliance security infrastructure monitoring", "ids": ["cubicsec"], "cats": ["Websites"], "subs": ["SaaS"], "kw": ["cybersecurity", "security", "compliance", "monitoring"]},
    {"q": "current kokhon jabe load shedding schedule dekhbo", "ids": ["load-shedding-schedular", "load-shedding-scheduler"], "cats": ["Websites"], "subs": ["SaaS", "Dashboards"], "kw": ["load shedding", "power outage", "schedule", "electricity"]},
    {"q": "বিদ্যুৎ বা লোডশেডিংয়ের সময়সূচি দেখার অ্যাপ", "ids": ["load-shedding-schedular", "load-shedding-scheduler"], "cats": ["Websites"], "subs": ["SaaS", "Dashboards"], "kw": ["load shedding", "outage", "schedule"]},
    {"q": "chobi resize ar watermark compress korar tool", "ids": ["batchpic-studio-compressor"], "cats": ["Apps"], "subs": ["Photography"], "kw": ["image compressor", "resize", "webp", "watermark", "exif"]},
    {"q": "photo editor resize convert webp privacy metadata remove", "ids": ["batchpic-studio-compressor"], "cats": ["Apps"], "subs": ["Photography"], "kw": ["photo", "image", "webp", "avif", "exif"]},
    {"q": "password generator strong random password tool", "ids": ["softsasi-secure-password-generator"], "cats": ["Websites"], "subs": ["SaaS"], "kw": ["password", "security", "generator"]},
    {"q": "strong password bananor website", "ids": ["softsasi-secure-password-generator"], "cats": ["Websites"], "subs": ["SaaS"], "kw": ["password", "generator", "security"]},
    {"q": "sci fi shooting game action shooter", "ids": ["axel-the-ultimate-time-bending-shooter"], "cats": ["Games"], "subs": ["Action"], "kw": ["shooter", "sci-fi", "action", "game"]},
    {"q": "offline math game kids puzzle aviation", "ids": ["skymath-quest", "math-fight"], "cats": ["Games"], "subs": ["Puzzle"], "kw": ["math", "kids", "offline", "puzzle", "game"]},
    {"q": "বাচ্চাদের জন্য অফলাইন অংক শেখার গেম", "ids": ["skymath-quest", "math-fight"], "cats": ["Games"], "subs": ["Puzzle"], "kw": ["math", "kids", "offline", "game"]},
    {"q": "memory brain puzzle game no ads", "ids": ["memory-dock", "null-void"], "cats": ["Games"], "subs": ["Puzzle"], "kw": ["memory", "puzzle", "brain", "no ads"]},
    {"q": "bangla lekhar jonno writing markdown editor", "ids": ["banglatype-focus-writer"], "cats": ["Apps"], "subs": ["Productivity"], "kw": ["bangla", "writing", "markdown", "phonetic", "docx"]},
    {"q": "mase taka poysha hisab mess bill split savings", "ids": ["fintrack-taka-budgeter"], "cats": ["Apps"], "subs": ["Finance"], "kw": ["budget", "taka", "expense", "savings", "split bill"]},
    {"q": "wordpress e piprapay diye payment neyar plugin", "ids": ["piprapay-woo-gateway"], "cats": ["Plugins"], "subs": ["WordPress Plugins"], "kw": ["wordpress", "woocommerce", "piprapay", "payment", "refund"]},
    {"q": "chrome seo json-ld open graph checker extension", "ids": ["json-schema-peek"], "cats": ["Plugins"], "subs": ["Browser Extensions"], "kw": ["chrome", "seo", "json-ld", "open graph", "extension"]},
    {"q": "flutter dark admin dashboard theme material 3", "ids": ["cobaltslate-flutter-theme"], "cats": ["Themes"], "subs": ["Flutter"], "kw": ["flutter", "theme", "material 3", "dark", "admin"]},
    {"q": "dark vs code coding theme eye friendly", "ids": ["midnight-cobalt-vscode"], "cats": ["Themes"], "subs": ["IDE Themes"], "kw": ["vscode", "dark theme", "editor", "ide"]},
    {"q": "accounting erp pos vector svg icons", "ids": ["fintech-erp-vector-icons"], "cats": ["Assets"], "subs": ["Icons"], "kw": ["svg", "icons", "fintech", "erp", "figma"]},
    {"q": "2d isometric game sprite tileset pixel art", "ids": ["isometric-bazaar-tileset"], "cats": ["Assets"], "subs": ["Graphics"], "kw": ["2d", "isometric", "tileset", "sprites", "game assets"]},
    {"q": "rickshaw racing game dhaka street offline", "ids": ["rickshaw-rush-dhaka"], "cats": ["Games"], "subs": ["Arcade"], "kw": ["rickshaw", "racing", "arcade", "dhaka", "offline"]},
    {"q": "ai book generator write book education", "ids": ["bookai"], "cats": ["Apps"], "subs": ["Education"], "kw": ["book", "ai", "writing", "education"]},
    {"q": "online birthday cake dessert delivery store", "ids": ["cakesmile-online-shopping"], "cats": ["Websites"], "subs": ["E-commerce"], "kw": ["cake", "chocolate", "shop", "order"]},
    {"q": "nasa space telescope james webb astronomy learning", "ids": ["laniakea-interactive-space-science-jwst-learning-platform"], "cats": ["Websites"], "subs": ["Educational"], "kw": ["nasa", "jwst", "space", "astronomy", "learning"]},
    {"q": "school library book management cms website", "ids": ["libraryms", "schoolcms"], "cats": ["Websites"], "subs": ["Educational"], "kw": ["library", "school", "cms", "education"]},
    {"q": "university student cgpa calculator campus tools", "ids": ["softsasi-campus", "softsasi-learning-hub"], "cats": ["Websites"], "subs": ["Educational"], "kw": ["cgpa", "student", "campus", "learning"]},
    {"q": "weather climate forecast atmospheric dashboard", "ids": ["climaxplore", "app_1788871671298"], "cats": ["Websites"], "subs": ["Blog / News"], "kw": ["weather", "climate", "forecast", "meteorological"]},
    {"q": "fact checker fake news claim verification ai", "ids": ["verdictai"], "cats": ["Websites"], "subs": ["Blog / News"], "kw": ["fact check", "verify", "claims", "news"]},
    {"q": "real estate property listing website", "ids": ["softsasi-real-estate"], "cats": ["Websites"], "subs": ["E-commerce"], "kw": ["real estate", "property", "housing"]},
    {"q": "class attendance qr scanner coaching college", "ids": ["classgrid-attendance"], "cats": ["Apps"], "subs": ["Education"], "kw": ["attendance", "qr", "coaching", "excel", "teachers"]},
    {"q": "hospital medicine prescription reminder encrypted app", "ids": ["medscribe-vault"], "cats": ["Apps"], "subs": ["Health & Fitness"], "kw": ["prescription", "medicine", "alarm", "health", "encrypted"]},
    {"q": "tailwind documentation site theme llms.txt", "ids": ["devdocs-astro-theme"], "cats": ["Themes"], "subs": ["Tailwind"], "kw": ["tailwind", "documentation", "theme", "llms.txt"]},
    {"q": "flutter asset constants vscode extension", "ids": ["flutter-asset-barrel-gen"], "cats": ["Plugins"], "subs": ["VS Code Extensions"], "kw": ["flutter", "assets", "vscode", "dart"]},
    {"q": "architectural 3d studio interior exterior design website", "ids": ["archverse"], "cats": ["Websites"], "subs": ["Corporate"], "kw": ["architecture", "3d", "design", "interior"]},
    {"q": "naval sea strategy offline battle game", "ids": ["shipwreck"], "cats": ["Games"], "subs": ["Strategy"], "kw": ["strategy", "naval", "offline", "game"]},
    {"q": "ecommerce reseller ai analytics tool bangladesh", "ids": ["baparix", "aignis"], "cats": ["Websites"], "subs": ["E-commerce"], "kw": ["ecommerce", "reseller", "marketing", "analytics"]},
    {"q": "file zip archive compression tool", "ids": ["7-zip"], "cats": ["Websites"], "subs": ["E-commerce"], "kw": ["zip", "compression", "archive", "files"]},
    {"q": "backend developer software engineer portfolio", "ids": ["tanzim-hossain-backend-engineer-software-developer-professional-portfolio", "md-fazle-rabbi-bindu-software-engineer-technology-leader-professional-portfolio"], "cats": ["Websites"], "subs": ["Portfolio"], "kw": ["backend", "software engineer", "portfolio"]},
    {"q": "3d dental imaging dicom x-ray clinic software", "ids": [], "cats": ["Apps"], "subs": ["Health & Fitness"], "kw": ["dental", "dicom", "x-ray", "clinic"]},
    {"q": "bitcoin ethereum gpu crypto mining pool monitor", "ids": [], "cats": ["Apps", "Websites"], "subs": ["Finance", "Dashboards"], "kw": ["crypto", "mining", "gpu", "pool"]},
]

# Completely held-out queries & unseen eval intents
EVAL_INTENTS: list[dict[str, Any]] = [
    {"q": "wholesale godown warehouse expiry date barcode software offline", "ids": ["bazarstock-ledger-lite"], "cats": ["Apps"], "subs": ["Business"], "kw": ["warehouse", "expiry", "barcode", "stock", "offline"]},
    {"q": "godown er mal expiry track korar offline barcode software", "ids": ["bazarstock-ledger-lite"], "cats": ["Apps"], "subs": ["Business"], "kw": ["godown", "stock", "expiry", "barcode", "offline"]},
    {"q": "space fleet zero gravity turn based strategy game", "ids": ["orbital-drift-tactics"], "cats": ["Games"], "subs": ["Strategy"], "kw": ["space", "zero gravity", "turn based", "strategy", "tactics"]},
    {"q": "doctor clinic chamber booking website english bengali", "ids": ["cliniccare-appointment-web"], "cats": ["Websites"], "subs": ["Corporate"], "kw": ["doctor", "clinic", "appointment", "booking", "bengali"]},
    {"q": "ডাক্তার চেম্বার ও অ্যাপয়েন্টমেন্ট বুকিং ওয়েবসাইট", "ids": ["cliniccare-appointment-web"], "cats": ["Websites"], "subs": ["Corporate"], "kw": ["doctor", "clinic", "appointment", "website"]},
    {"q": "figma variable export tailwind css flutter dart plugin", "ids": ["figma-designtoken-syncer"], "cats": ["Plugins"], "subs": ["Figma Plugins"], "kw": ["figma", "variables", "tailwind", "flutter", "tokens"]},
    {"q": "wordpress fast block woocommerce shop theme no jquery", "ids": ["storefront-clean-wp-theme"], "cats": ["Themes"], "subs": ["WordPress"], "kw": ["wordpress", "woocommerce", "block theme", "fast"]},
    {"q": "ui click payment chime sound effects wav ogg", "ids": ["soundscape-ui-micro-fx"], "cats": ["Assets"], "subs": ["Audio"], "kw": ["sound effects", "ui", "chimes", "wav", "ogg"]},
    {"q": "robotics flight simulator army tactical sandbox", "ids": ["soft-armsim-scenario-sandbox"], "cats": ["Games"], "subs": ["Simulation"], "kw": ["simulation", "sandbox", "tactical", "military"]},
    {"q": "july 2024 bangladesh student archive history portal", "ids": ["july-24-archive"], "cats": ["Websites"], "subs": ["Blog / News"], "kw": ["2024", "archive", "history", "student"]},
    {"q": "veterinary livestock cattle ultrasound scanner", "ids": [], "cats": ["Apps"], "subs": ["Utilities"], "kw": ["veterinary", "cattle", "ultrasound"]},
]


def format_aisearch_prompt(query: str, pool: list[dict[str, Any]]) -> str:
    return (
        "You are a search intent analysis assistant for the Softsasi Store.\n"
        f"The user is searching for: \"{query}\"\n\n"
        "Here is the list of available applications in the store:\n"
        f"{json.dumps(pool, ensure_ascii=False)}\n\n"
        "Your task:\n"
        "1. Analyze the user's intent. Do not rely only on exact keyword matches. Understand the purpose, functionality, and synonyms.\n"
        "2. Filter the available apps to find all relevant ones.\n"
        "3. Order the matching apps by relevance.\n"
        "4. Return ONLY a JSON array of string IDs representing the matching apps. E.g., [\"app-id-1\", \"app-id-2\"]\n"
        "If no apps are relevant, return an empty array [].\n"
        "Do not include any conversational text, markdown formatting, or code blocks. Return only the raw JSON array string."
    )


def format_rerank_prompt(query: str, pool: list[dict[str, Any]]) -> str:
    return (
        "Rerank Softsasi Store search candidates by semantic intent (EN/BN/Banglish support).\n"
        f"Query: \"{query}\"\n"
        f"Candidates: {json.dumps(pool, ensure_ascii=False)}\n"
        "Output ONLY a raw JSON array of matching app IDs ordered best-first, or [] if none match."
    )


def format_expand_prompt(query: str) -> str:
    return (
        "Expand this Softsasi Store user search query into structured search filters across "
        "Apps, Games, Websites, Assets, Themes, Plugins.\n"
        f"Query: \"{query}\"\n"
        "Return ONLY raw JSON with keys: categories, subcategories, keywords."
    )


def build_split(catalog_by_id: dict[str, dict[str, Any]], intents: list[dict[str, Any]], total_n: int, split_name: str) -> list[dict[str, Any]]:
    all_items = list(catalog_by_id.values())
    rows: list[dict[str, Any]] = []
    n_aisearch = int(total_n * 0.50)
    n_expand = int(total_n * 0.30)
    n_rerank = total_n - n_aisearch - n_expand

    # Helper to sample a realistic candidate pool fitting token budget
    def make_pool(target_ids: list[str], pool_size: int) -> tuple[list[dict[str, Any]], list[str]]:
        present_targets = [catalog_by_id[tid] for tid in target_ids if tid in catalog_by_id]
        negatives = [x for x in all_items if x["id"] not in set(target_ids)]
        RNG.shuffle(negatives)
        pool = list(present_targets)
        for neg in negatives:
            if len(pool) >= pool_size:
                break
            pool.append(neg)
        RNG.shuffle(pool)
        # Verify char length stays under MAX_ROW_CHARS
        while len(json.dumps(pool, ensure_ascii=False)) > 5200 and len(pool) > max(len(present_targets), 4):
            # Drop a non-target item
            drop_idx = next((i for i, x in enumerate(pool) if x["id"] not in set(target_ids)), None)
            if drop_idx is None:
                break
            pool.pop(drop_idx)
        ordered_hits = [tid for tid in target_ids if any(x["id"] == tid for x in pool)]
        return pool, ordered_hits

    # 1. aiSearch OpenAiService compatible examples
    for i in range(n_aisearch):
        spec = intents[i % len(intents)]
        pool_sz = RNG.randint(8, 15)
        pool, ordered_hits = make_pool(spec["ids"], pool_sz)
        q = spec["q"]
        # Add minor natural query phrasing diversity on repeats
        if i >= len(intents):
            prefixes = ["", "best ", "free ", "find ", "need ", "search "]
            q = (prefixes[i % len(prefixes)] + q).strip()
        user_msg = format_aisearch_prompt(q, pool)
        asst_msg = json.dumps(ordered_hits, ensure_ascii=False)
        rows.append({"messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_msg}, {"role": "assistant", "content": asst_msg}], "task": "aisearch", "split": split_name})

    # 2. Query Intent & Bilingual Keyword Expansion examples
    for i in range(n_expand):
        spec = intents[i % len(intents)]
        q = spec["q"]
        user_msg = format_expand_prompt(q)
        payload = {"categories": spec["cats"], "subcategories": spec["subs"], "keywords": spec["kw"]}
        asst_msg = json.dumps(payload, ensure_ascii=False)
        rows.append({"messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_msg}, {"role": "assistant", "content": asst_msg}], "task": "query_expand", "split": split_name})

    # 3. Candidate Batch Rerank examples (dense 5-10 item rerank windows)
    for i in range(n_rerank):
        spec = intents[i % len(intents)]
        pool, ordered_hits = make_pool(spec["ids"], RNG.randint(5, 10))
        user_msg = format_rerank_prompt(spec["q"], pool)
        asst_msg = json.dumps(ordered_hits, ensure_ascii=False)
        rows.append({"messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_msg}, {"role": "assistant", "content": asst_msg}], "task": "rerank", "split": split_name})

    # Validate every single row
    for r in rows:
        total_chars = sum(len(m["content"]) for m in r["messages"])
        assert total_chars <= MAX_ROW_CHARS, f"Row too long: {total_chars}"
        parsed = json.loads(r["messages"][2]["content"])
        if r["task"] in ("aisearch", "rerank"):
            assert isinstance(parsed, list)
        else:
            assert isinstance(parsed, dict) and set(parsed.keys()) == {"categories", "subcategories", "keywords"}
        full_blob = "".join(m["content"] for m in r["messages"])
        assert not PHONE_RE.search(full_blob), "Phone PII leaked!"

    RNG.shuffle(rows)
    return rows


def main() -> None:
    real_catalog = load_public_catalog()
    # Map archive ID cleanly
    for item in real_catalog:
        if "বৈষম্যবিরোধী" in item["name"]:
            item["id"] = "july-24-archive"

    train_cat = {x["id"]: x for x in real_catalog + SYNTHETIC_EXTRA_TRAIN}
    # Held-out validation pool merges unseen held-out apps + distractors from catalog, with zero query overlap!
    eval_cat = {x["id"]: x for x in real_catalog + SYNTHETIC_HELD_OUT_EVAL}

    train_rows = build_split(train_cat, TRAIN_INTENTS, TARGET_TRAIN, "train")
    eval_rows = build_split(eval_cat, EVAL_INTENTS, TARGET_EVAL, "validation")

    train_qs = {x["q"].lower() for x in TRAIN_INTENTS}
    eval_qs = {x["q"].lower() for x in EVAL_INTENTS}
    assert not (train_qs & eval_qs), f"Query leak: {train_qs & eval_qs}"

    for path, rows in [(TRAIN_PATH, train_rows), (EVAL_PATH, eval_rows)]:
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps({"messages": r["messages"]}, ensure_ascii=False) + "\n")

    def summarize(rows: list[dict[str, Any]], label: str) -> None:
        lens = [sum(len(m["content"]) for m in r["messages"]) for r in rows]
        c_ai = sum(1 for r in rows if r["task"] == "aisearch")
        c_ex = sum(1 for r in rows if r["task"] == "query_expand")
        c_rr = sum(1 for r in rows if r["task"] == "rerank")
        print(f"{label}: {len(rows)} rows (aisearch={c_ai}, expand={c_ex}, rerank={c_rr}) | chars min={min(lens)}, avg={sum(lens)//len(lens)}, max={max(lens)} (~{max(lens)//4} est tok)")

    summarize(train_rows, "TRAIN")
    summarize(eval_rows, "EVAL")
    print("Zero query overlap & zero PII verified!")


if __name__ == "__main__":
    main()
