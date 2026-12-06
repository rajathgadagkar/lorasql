"""Multi-schema SQLite Text-to-SQL benchmark dataset with train/eval splits and JSONL export."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SchemaSpec:
    """Self-contained SQLite schema with DDL and deterministic seed data."""

    name: str
    ddl: str
    seed_sql: str

    def create_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(":memory:")
        conn.executescript(self.ddl)
        conn.executescript(self.seed_sql)
        return conn


@dataclass(frozen=True)
class EvalExample:
    """A single natural-language-to-SQL example with ground-truth SQL and difficulty tag."""

    example_id: str
    schema: str
    question: str
    gold_sql: str
    difficulty: str  # "easy" | "medium" | "hard"
    order_sensitive: bool = False


SCHEMAS: dict[str, SchemaSpec] = {
    "ecommerce": SchemaSpec(
        name="ecommerce",
        ddl="""\
CREATE TABLE customers (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    tier TEXT NOT NULL,
    country TEXT NOT NULL
);
CREATE TABLE orders (
    id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers(id),
    amount REAL NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL
);
""",
        seed_sql="""\
INSERT INTO customers VALUES
    (1, 'Alice Chen', 'enterprise', 'US'),
    (2, 'Bob Patel', 'pro', 'IN'),
    (3, 'Cara Diaz', 'free', 'US'),
    (4, 'Dan Kim', 'enterprise', 'KR'),
    (5, 'Eva Novak', 'pro', 'DE');
INSERT INTO orders VALUES
    (101, 1, 450.0, 'completed', '2026-01-10'),
    (102, 1, 300.0, 'completed', '2026-02-14'),
    (103, 2, 120.0, 'completed', '2026-01-20'),
    (104, 2, 80.0, 'refunded', '2026-02-01'),
    (105, 3, 25.0, 'completed', '2026-03-05'),
    (106, 4, 900.0, 'completed', '2026-03-11'),
    (107, 5, 210.0, 'pending', '2026-03-15');
""",
    ),
    "university": SchemaSpec(
        name="university",
        ddl="""\
CREATE TABLE students (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    major TEXT NOT NULL,
    gpa REAL NOT NULL
);
CREATE TABLE courses (
    id INTEGER PRIMARY KEY,
    code TEXT NOT NULL,
    department TEXT NOT NULL,
    credits INTEGER NOT NULL
);
CREATE TABLE enrollments (
    student_id INTEGER NOT NULL REFERENCES students(id),
    course_id INTEGER NOT NULL REFERENCES courses(id),
    grade REAL NOT NULL
);
""",
        seed_sql="""\
INSERT INTO students VALUES
    (1, 'Aarav', 'CS', 3.9),
    (2, 'Maya', 'CS', 3.5),
    (3, 'Liam', 'Math', 3.8),
    (4, 'Sofia', 'Physics', 3.2),
    (5, 'Noah', 'CS', 3.7);
INSERT INTO courses VALUES
    (10, 'CS101', 'CS', 4),
    (20, 'CS229', 'CS', 4),
    (30, 'MATH201', 'Math', 3),
    (40, 'PHYS101', 'Physics', 4);
INSERT INTO enrollments VALUES
    (1, 10, 95.0),
    (1, 20, 92.0),
    (2, 10, 84.0),
    (3, 30, 91.0),
    (3, 20, 88.0),
    (4, 40, 79.0),
    (5, 10, 89.0);
""",
    ),
    "saas_billing": SchemaSpec(
        name="saas_billing",
        ddl="""\
CREATE TABLE workspaces (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    plan TEXT NOT NULL,
    seats INTEGER NOT NULL
);
CREATE TABLE invoices (
    id INTEGER PRIMARY KEY,
    workspace_id INTEGER NOT NULL REFERENCES workspaces(id),
    amount_usd REAL NOT NULL,
    paid INTEGER NOT NULL
);
""",
        seed_sql="""\
INSERT INTO workspaces VALUES
    (1, 'Acme AI', 'scale', 25),
    (2, 'Vertex Labs', 'pro', 8),
    (3, 'Indie Dev', 'starter', 2),
    (4, 'Orbital Inc', 'scale', 40);
INSERT INTO invoices VALUES
    (1, 1, 2500.0, 1),
    (2, 1, 2500.0, 1),
    (3, 2, 400.0, 1),
    (4, 2, 400.0, 0),
    (5, 3, 50.0, 1),
    (6, 4, 4000.0, 1),
    (7, 4, 4000.0, 0);
""",
    ),
}


# Canonical SQL targets paired with distinct training paraphrases and held-out eval questions
_TASK_BANK: list[tuple[str, str, str, bool, list[str], str]] = [
    # --- ecommerce ---
    (
        "ec_total_customers",
        "ecommerce",
        "easy",
        False,
        [
            "How many customers are in the database?",
            "Count the total number of customers.",
            "Return the total customer count.",
            "Number of all registered customers.",
        ],
        "What is the total count of customers?",
    ),
    (
        "ec_enterprise_names",
        "ecommerce",
        "easy",
        False,
        [
            "List the names of all enterprise customers.",
            "Show customer names on the enterprise tier.",
            "Which customers have tier enterprise?",
            "Get names for enterprise tier accounts.",
        ],
        "Return the names of customers in the enterprise tier.",
    ),
    (
        "ec_completed_revenue",
        "ecommerce",
        "medium",
        False,
        [
            "What is the total revenue from completed orders?",
            "Sum the order amounts where status is completed.",
            "Calculate total completed order sales.",
            "Total amount of all completed orders.",
        ],
        "Compute the sum of amounts for completed orders.",
    ),
    (
        "ec_orders_by_status",
        "ecommerce",
        "medium",
        False,
        [
            "Count how many orders exist for each status.",
            "Group orders by status and return the count.",
            "Show order count per status.",
            "Breakdown of order totals by status.",
        ],
        "Return the number of orders grouped by status.",
    ),
    (
        "ec_revenue_per_customer",
        "ecommerce",
        "hard",
        False,
        [
            "Show total completed spend for each customer name.",
            "Sum completed order amounts per customer name.",
            "Join customers and completed orders to get total revenue per customer.",
            "Total completed order value by customer name.",
        ],
        "Calculate total completed order amount for each customer name.",
    ),
    (
        "ec_top_spender",
        "ecommerce",
        "hard",
        True,
        [
            "Who is the top spending customer by completed orders?",
            "Find the customer name with the highest completed order total.",
            "Return the single customer with maximum completed spend.",
            "Top 1 customer by total completed order amount.",
        ],
        "Which customer has the highest total completed order amount?",
    ),
    # --- university ---
    (
        "uni_cs_students",
        "university",
        "easy",
        False,
        [
            "List the names of all CS students.",
            "Which students are majoring in CS?",
            "Show student names whose major is CS.",
            "Get all CS major student names.",
        ],
        "Return the names of students majoring in CS.",
    ),
    (
        "uni_avg_gpa_by_major",
        "university",
        "medium",
        False,
        [
            "What is the average GPA for each major?",
            "Calculate mean GPA grouped by major.",
            "Show major and average student GPA.",
            "Average GPA per academic major.",
        ],
        "Compute the average GPA grouped by major.",
    ),
    (
        "uni_high_gpa_count",
        "university",
        "easy",
        False,
        [
            "How many students have a GPA above 3.6?",
            "Count students with GPA strictly greater than 3.6.",
            "Number of students whose GPA exceeds 3.6.",
            "Total students with GPA > 3.6.",
        ],
        "What is the count of students with GPA greater than 3.6?",
    ),
    (
        "uni_enrollment_per_course",
        "university",
        "hard",
        False,
        [
            "How many students are enrolled in each course code?",
            "Count enrollments per course code.",
            "Show course code and enrollment count.",
            "Join courses and enrollments to count students per course.",
        ],
        "Return each course code with its total number of enrolled students.",
    ),
    (
        "uni_avg_grade_per_student",
        "university",
        "hard",
        False,
        [
            "What is the average grade for each student name?",
            "Compute mean enrollment grade per student.",
            "Join students and enrollments for average grade by name.",
            "Show student name and their average course grade.",
        ],
        "Calculate the average enrollment grade for each student name.",
    ),
    (
        "uni_top_gpa_students",
        "university",
        "medium",
        True,
        [
            "List the top 2 students by GPA.",
            "Show names of the two highest GPA students.",
            "Top two student names ordered by GPA descending.",
            "Which 2 students have the highest GPA?",
        ],
        "Return the names of the top 2 students ordered by GPA descending.",
    ),
    # --- saas_billing ---
    (
        "saas_total_seats",
        "saas_billing",
        "easy",
        False,
        [
            "What is the total number of seats across all workspaces?",
            "Sum all seats in the workspaces table.",
            "Total provisioned workspace seats.",
            "Calculate total seats across workspaces.",
        ],
        "Compute the sum of seats across all workspaces.",
    ),
    (
        "saas_unpaid_total",
        "saas_billing",
        "medium",
        False,
        [
            "What is the total unpaid invoice amount in USD?",
            "Sum amount_usd for invoices where paid is 0.",
            "Total outstanding unpaid invoice dollars.",
            "Calculate unpaid billing total.",
        ],
        "Compute the sum of amount_usd for unpaid invoices.",
    ),
    (
        "saas_workspaces_by_plan",
        "saas_billing",
        "medium",
        False,
        [
            "Count workspaces for each plan.",
            "Group workspaces by plan and count them.",
            "How many workspaces are on each plan?",
            "Workspace count per subscription plan.",
        ],
        "Return the number of workspaces grouped by plan.",
    ),
    (
        "saas_paid_per_workspace",
        "saas_billing",
        "hard",
        False,
        [
            "Show total paid revenue per workspace name.",
            "Sum paid invoice amount_usd by workspace name.",
            "Join workspaces and paid invoices for revenue per workspace.",
            "Paid billing total for each workspace name.",
        ],
        "Calculate total paid invoice amount_usd for each workspace name.",
    ),
    (
        "saas_scale_workspaces",
        "saas_billing",
        "easy",
        False,
        [
            "List workspace names on the scale plan.",
            "Which workspaces use the scale plan?",
            "Show names of scale plan workspaces.",
            "Get workspace names where plan is scale.",
        ],
        "Return the names of workspaces on the scale plan.",
    ),
    (
        "saas_largest_workspace",
        "saas_billing",
        "medium",
        True,
        [
            "Which workspace has the most seats?",
            "Find the workspace name with the highest seat count.",
            "Top 1 workspace name ordered by seats descending.",
            "Largest workspace by number of seats.",
        ],
        "Return the workspace name with the maximum number of seats.",
    ),
]

_GOLD_SQL_BY_ID: dict[str, str] = {
    "ec_total_customers": "SELECT COUNT(*) FROM customers",
    "ec_enterprise_names": "SELECT name FROM customers WHERE tier = 'enterprise'",
    "ec_completed_revenue": "SELECT SUM(amount) FROM orders WHERE status = 'completed'",
    "ec_orders_by_status": "SELECT status, COUNT(*) FROM orders GROUP BY status",
    "ec_revenue_per_customer": (
        "SELECT c.name, SUM(o.amount) FROM customers c "
        "JOIN orders o ON c.id = o.customer_id "
        "WHERE o.status = 'completed' GROUP BY c.name"
    ),
    "ec_top_spender": (
        "SELECT c.name FROM customers c "
        "JOIN orders o ON c.id = o.customer_id "
        "WHERE o.status = 'completed' GROUP BY c.name "
        "ORDER BY SUM(o.amount) DESC LIMIT 1"
    ),
    "uni_cs_students": "SELECT name FROM students WHERE major = 'CS'",
    "uni_avg_gpa_by_major": "SELECT major, AVG(gpa) FROM students GROUP BY major",
    "uni_high_gpa_count": "SELECT COUNT(*) FROM students WHERE gpa > 3.6",
    "uni_enrollment_per_course": (
        "SELECT c.code, COUNT(*) FROM courses c "
        "JOIN enrollments e ON c.id = e.course_id GROUP BY c.code"
    ),
    "uni_avg_grade_per_student": (
        "SELECT s.name, AVG(e.grade) FROM students s "
        "JOIN enrollments e ON s.id = e.student_id GROUP BY s.name"
    ),
    "uni_top_gpa_students": "SELECT name FROM students ORDER BY gpa DESC LIMIT 2",
    "saas_total_seats": "SELECT SUM(seats) FROM workspaces",
    "saas_unpaid_total": "SELECT SUM(amount_usd) FROM invoices WHERE paid = 0",
    "saas_workspaces_by_plan": "SELECT plan, COUNT(*) FROM workspaces GROUP BY plan",
    "saas_paid_per_workspace": (
        "SELECT w.name, SUM(i.amount_usd) FROM workspaces w "
        "JOIN invoices i ON w.id = i.workspace_id "
        "WHERE i.paid = 1 GROUP BY w.name"
    ),
    "saas_scale_workspaces": "SELECT name FROM workspaces WHERE plan = 'scale'",
    "saas_largest_workspace": "SELECT name FROM workspaces ORDER BY seats DESC LIMIT 1",
}


def get_train_split() -> list[EvalExample]:
    """Return the training split (72 diverse natural-language -> SQL pairs)."""
    examples: list[EvalExample] = []
    for task_id, schema, diff, ordered, train_qs, _ in _TASK_BANK:
        gold = _GOLD_SQL_BY_ID[task_id]
        for idx, q in enumerate(train_qs):
            examples.append(
                EvalExample(
                    example_id=f"{task_id}_tr{idx}",
                    schema=schema,
                    question=q,
                    gold_sql=gold,
                    difficulty=diff,
                    order_sensitive=ordered,
                )
            )
    return examples


def get_eval_split() -> list[EvalExample]:
    """Return the held-out evaluation split (18 unseen phrasings across 3 schemas)."""
    examples: list[EvalExample] = []
    for task_id, schema, diff, ordered, _, eval_q in _TASK_BANK:
        examples.append(
            EvalExample(
                example_id=task_id,
                schema=schema,
                question=eval_q,
                gold_sql=_GOLD_SQL_BY_ID[task_id],
                difficulty=diff,
                order_sensitive=ordered,
            )
        )
    return examples


def export_instruction_jsonl(output_dir: Path) -> tuple[Path, Path]:
    """Export train and eval splits in standard instruction-tuning JSONL for PEFT/QLoRA."""
    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train.jsonl"
    eval_path = output_dir / "eval.jsonl"

    def write_split(path: Path, items: list[EvalExample]) -> None:
        lines: list[str] = []
        for ex in items:
            ddl = SCHEMAS[ex.schema].ddl.strip()
            record = {
                "id": ex.example_id,
                "schema": ex.schema,
                "difficulty": ex.difficulty,
                "instruction": "Convert the natural-language question into a valid SQLite query using the provided schema.",
                "input": f"Schema ({ex.schema}):\n{ddl}\n\nQuestion: {ex.question}",
                "output": ex.gold_sql,
            }
            lines.append(json.dumps(record))
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    write_split(train_path, get_train_split())
    write_split(eval_path, get_eval_split())
    return train_path, eval_path
