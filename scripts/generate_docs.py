"""Generate a small, deterministic set of synthetic company knowledge documents."""

import re
from pathlib import Path
from typing import TypedDict

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "documents"


class KnowledgeDocument(TypedDict):
    """Structure for one synthetic knowledge-base document."""

    title: str
    category: str
    owner: str
    sections: list[tuple[str, str]]


DOCUMENTS: list[KnowledgeDocument] = [
    {
        "title": "Annual Leave and Holidays",
        "category": "hr",
        "owner": "People Operations",
        "sections": [
            (
                "Annual leave allowance",
                "Full-time employees receive 20 days of paid annual leave per calendar year, "
                "in addition to the public holidays observed by the company. Part-time leave "
                "is calculated in proportion to contracted working hours. New employees receive "
                "a prorated allowance based on their start date. The employee portal shows the "
                "current balance; employees should check it before making travel arrangements.",
            ),
            (
                "Requesting time off",
                "Submit annual leave requests in the employee portal at least 10 working days "
                "before the first day away. A manager must approve the request before travel is "
                "booked. Teams should coordinate dates so critical work remains covered. Requests "
                "for five or more consecutive working days should be submitted at least four weeks "
                "ahead. The manager may suggest different dates when several team members request "
                "the same period.",
            ),
            (
                "Carryover and cancellation",
                "Employees may carry over up to five unused annual leave days into the next "
                "calendar year. Carried days must be used by March 31 or they expire, unless local "
                "law requires otherwise. To cancel approved leave, update the portal and notify "
                "the manager as soon as possible. The portal balance is the official record; "
                "questions about an incorrect balance should be sent to People Operations.",
            ),
        ],
    },
    {
        "title": "Sick Leave and Absence Reporting",
        "category": "hr",
        "owner": "People Operations",
        "sections": [
            (
                "Reporting an absence",
                "If illness prevents an employee from working, notify the manager and People "
                "Operations before the normal start time on the first day of absence. A message "
                "should include an estimated return date when known, but employees do not need to "
                "share a diagnosis with their team. If the absence continues, provide an update "
                "each workday unless the manager agrees to a different check-in schedule.",
            ),
            (
                "Sick leave allowance",
                "The company provides 10 paid sick days per calendar year for eligible full-time "
                "employees. Local employment law and an employee's contract take precedence if "
                "they provide a greater entitlement. Unused sick days do not carry over and are "
                "not paid out. The employee portal records absence dates, while medical documents "
                "are submitted privately to People Operations when required.",
            ),
            (
                "Returning to work",
                "Employees should tell their manager when they expect to return. A return-to-work "
                "conversation may be arranged after an extended absence to discuss support or "
                "temporary adjustments. Medical information is confidential and is only shared "
                "with people who need it to arrange workplace support. Managers must not request "
                "medical details in a public team channel.",
            ),
        ],
    },
    {
        "title": "New Employee Onboarding",
        "category": "onboarding",
        "owner": "People Operations",
        "sections": [
            (
                "Before the first day",
                "The hiring manager submits the equipment request at least five business days "
                "before the employee starts. People Operations sends the employment paperwork "
                "and first-week schedule. The employee should complete required forms before "
                "their start date and contact the onboarding coordinator if a link does not work. "
                "Equipment is shipped only after the employee confirms the delivery address.",
            ),
            (
                "First-week schedule",
                "On the first day, the employee meets their manager, confirms access to the "
                "employee portal, and reviews the team handbook. During the first week, the "
                "employee attends security training, meets their onboarding buddy, and agrees on "
                "30-day goals with their manager. The buddy can answer everyday questions but "
                "does not approve expenses or access permissions.",
            ),
            (
                "Accounts and access",
                "The IT team creates the company email account and identity-provider profile "
                "before the start date. Access to engineering, finance, or customer systems is "
                "granted only after manager approval and completion of required training. "
                "Employees must use multi-factor authentication. Report missing access through "
                "the IT service desk rather than using another employee's account.",
            ),
        ],
    },
    {
        "title": "Remote Work and Equipment",
        "category": "hr",
        "owner": "People Operations",
        "sections": [
            (
                "Remote work arrangement",
                "Eligible employees may work remotely up to three days per week with manager "
                "approval. Teams agree on shared in-office days each quarter. Employees working "
                "remotely must be reachable during their agreed working hours and keep their "
                "calendar current. A remote arrangement does not change the employee's "
                "contracted location or working hours.",
            ),
            (
                "Equipment and expenses",
                "The company provides a laptop and standard peripherals for work. A one-time "
                "home-office allowance of up to 300 dollars may be claimed with receipts during "
                "the first 60 days of employment. Submit the claim through the expense portal "
                "using the category Home Office Setup. Personal furniture purchases above the "
                "allowance require written approval before purchase.",
            ),
            (
                "Security at home",
                "Use the company laptop and approved VPN when accessing internal systems from "
                "public or shared networks. Lock the screen whenever leaving the device "
                "unattended. Do not print confidential documents at a shared workspace. Lost "
                "devices or suspected account compromise must be reported to the security team "
                "immediately through the incident hotline.",
            ),
        ],
    },
    {
        "title": "Expense Reimbursement",
        "category": "finance",
        "owner": "Finance Operations",
        "sections": [
            (
                "Eligible expenses",
                "Reasonable business travel, approved customer meetings, and pre-authorized "
                "software purchases may be reimbursed. Personal purchases, traffic fines, and "
                "alcohol are not reimbursable. Any single purchase above 500 dollars requires "
                "manager approval before it is made. Software subscriptions also require IT "
                "security review before purchase, even when the price is below that limit.",
            ),
            (
                "Submitting a claim",
                "Submit expenses in the finance portal within 30 calendar days of the purchase. "
                "Attach an itemized receipt and select the correct cost center. For a missing "
                "receipt, provide a written explanation and proof of payment. Claims submitted "
                "after 30 days may be delayed or rejected; exceptions require approval from "
                "Finance Operations.",
            ),
            (
                "Payment timing",
                "A manager reviews the claim first, then Finance Operations checks policy "
                "compliance. Approved reimbursements are paid in the next payroll cycle, "
                "provided the claim was submitted before the monthly payroll cutoff. The portal "
                "shows the claim status and reviewer comments. Contact Finance Operations if an "
                "approved claim has not appeared after two payroll cycles.",
            ),
        ],
    },
    {
        "title": "Product Billing and Invoices",
        "category": "product",
        "owner": "Billing Team",
        "sections": [
            (
                "Billing cycle",
                "Paid subscriptions renew on the same calendar day each month as the original "
                "purchase. If that day does not exist in a month, renewal occurs on that month's "
                "last day. The account owner can see the next renewal date under Settings, then "
                "Billing. Plan changes take effect immediately, and the invoice shows any "
                "prorated charge or credit.",
            ),
            (
                "Invoices and tax details",
                "Invoices are available to account owners in the Billing page as downloadable "
                "PDF files. To update a billing address or tax identification number, edit the "
                "billing profile before the next invoice is issued. Changes do not retroactively "
                "alter a finalized invoice. Contact billing support with the invoice number if a "
                "company name or tax detail needs correction.",
            ),
            (
                "Failed payments",
                "When a payment fails, the service sends an email to the account owner and retries "
                "the payment after three days. The account owner can update the payment method "
                "from the Billing page. If payment remains unsuccessful after seven days, the "
                "workspace switches to read-only mode. Existing data remains available while "
                "read-only; creating or editing content is disabled until payment succeeds.",
            ),
        ],
    },
    {
        "title": "Subscription Cancellation and Refunds",
        "category": "product",
        "owner": "Billing Team",
        "sections": [
            (
                "Canceling a subscription",
                "An account owner can cancel a subscription from Settings, then Billing, then "
                "Cancel Plan. Cancellation stops the next renewal but keeps paid features active "
                "until the end of the current billing period. Canceling a plan does not delete "
                "workspace content. The owner can export data before the retention period ends.",
            ),
            (
                "Refund eligibility",
                "Customers may request a refund within 14 calendar days of their first paid "
                "subscription charge. Renewal charges are not normally refundable. Duplicate "
                "charges and verified billing errors are reviewed regardless of the 14-day "
                "period. Refunds are returned to the original payment method after approval; "
                "bank processing time varies.",
            ),
            (
                "Requesting a refund",
                "Submit a refund request through the billing support form and include the "
                "workspace name, invoice number, and reason for the request. Do not include full "
                "payment card details. Billing Support responds within two business days. An "
                "approved refund usually appears within five to ten business days, depending on "
                "the payment provider.",
            ),
        ],
    },
    {
        "title": "Customer Support and Service Incidents",
        "category": "support",
        "owner": "Customer Support",
        "sections": [
            (
                "Support channels",
                "Customers can contact support through the in-product help widget or by emailing "
                "support@example.test. Include the workspace name, approximate time of the issue, "
                "and steps to reproduce it. Never send passwords, secret keys, or full payment "
                "details. The support team may request a sanitized screenshot or request ID to "
                "investigate.",
            ),
            (
                "Response targets",
                "Critical outages affecting all users receive an initial response within one "
                "hour, around the clock. High-impact issues affecting a core feature receive an "
                "initial response within four business hours. General questions receive a "
                "response within one business day. These are response targets, not guaranteed "
                "resolution times.",
            ),
            (
                "Reporting a security issue",
                "Report suspected unauthorized access through the Security contact form and "
                "select Urgent. Provide relevant timestamps and affected workspace identifiers, "
                "but do not attach sensitive customer data. The security team acknowledges "
                "urgent reports within one hour. For an active compromise, rotate affected "
                "credentials immediately and tell support which credentials were rotated.",
            ),
        ],
    },
]


def slugify(value: str) -> str:
    """Convert a title into a stable, filesystem-friendly name."""
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")


def render_document(document: KnowledgeDocument) -> str:
    """Render one document with source metadata and readable section headings."""
    body = "\n\n".join(
        f"## {heading}\n\n{text}" for heading, text in document["sections"]
    )
    return (
        f"# {document['title']}\n\n"
        f"- Category: {document['category']}\n"
        f"- Owner: {document['owner']}\n"
        "- Document type: Internal knowledge base\n\n"
        f"{body}\n"
    )


def main() -> None:
    """Write the deterministic sample corpus to the project data directory."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    for document in DOCUMENTS:
        filename = f"{slugify(str(document['title']))}.md"
        (DATA_DIR / filename).write_text(
            render_document(document),
            encoding="utf-8",
        )

    print(f"Generated {len(DOCUMENTS)} synthetic documents in {DATA_DIR}")


if __name__ == "__main__":
    main()
