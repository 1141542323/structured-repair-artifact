# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

"""Build synthetic long-prompt request streams for selective prefill experiments.

The output format is compatible with the existing sem-delta JSONL readers:
each line contains at least ``request_id``, ``dataset``, ``split``,
``question``, ``prompt``, ``answer``, and ``gold_answer``.
"""

# Standard
import argparse
import json
from pathlib import Path
from typing import Any


DEFAULT_OUTPUT = (
    Path(__file__).resolve().parent
    / "data"
    / "benchmark"
    / "selective_prefill_sparse_reuse_200.jsonl"
)
DEFAULT_ADVERSARIAL_OUTPUT = (
    Path(__file__).resolve().parent
    / "data"
    / "benchmark"
    / "selective_prefill_sparse_reuse_200_adversarial.jsonl"
)
DEFAULT_FIELD_TRAP_OUTPUT = (
    Path(__file__).resolve().parent
    / "data"
    / "benchmark"
    / "selective_prefill_sparse_reuse_200_field_trap.jsonl"
)
DEFAULT_FINAL_SUMMARY_TRAP_OUTPUT = (
    Path(__file__).resolve().parent
    / "data"
    / "benchmark"
    / "selective_prefill_sparse_reuse_200_final_summary_trap.jsonl"
)

OWNER_NAMES = [
    "Mira Chen",
    "Jon Bell",
    "Asha Rao",
    "Nora Vale",
    "Owen Pike",
    "Lina Park",
    "Eli Stone",
    "Ruth Imani",
    "Theo Marsh",
    "Ivy Zhou",
]

REGIONS = [
    "north corridor",
    "east depot",
    "central yard",
    "south annex",
    "west intake",
]

PROGRAMS = [
    "cold-chain maintenance",
    "invoice reconciliation",
    "field sensor calibration",
    "customer retention review",
    "warehouse capacity audit",
]

TRAP_TYPES = [
    "placeholder_template_trap",
    "legacy_variance_alias_trap",
    "neighbor_shadow_answer_trap",
    "comma_delimiter_trap",
]

FIELD_TRAP_TYPES = [
    "stale_reference_summary_trap",
    "single_field_limit_shadow_trap",
    "single_field_owner_shadow_trap",
    "single_field_route_shadow_trap",
    "answer_placeholder_shell_trap",
]

FINAL_SUMMARY_TRAP_TYPES = [
    "final_summary_limit_overwrite",
    "tail_overwrite_owner",
    "field_consistent_wrong_summary_priority",
    "coupled_priority_limit_trap",
    "coupled_route_owner_trap",
]


def _variant_values(cluster_id: int, variant_id: int) -> dict[str, Any]:
    """Return the sparse-edit values used by one record."""

    route_code = f"RT-{cluster_id:02d}-{variant_id:02d}"
    priority_band = ["green", "green", "amber", "green", "amber"][
        variant_id % 5
    ]
    variance_limit = f"{2.0 + (variant_id % 7) * 0.15:.2f}%"
    owner = OWNER_NAMES[(cluster_id + variant_id) % len(OWNER_NAMES)]
    inspection_hour = 7 + (variant_id % 9)
    answer = (
        f"route={route_code}; priority={priority_band}; owner={owner}; "
        f"limit={variance_limit}"
    )
    return {
        "route_code": route_code,
        "priority_band": priority_band,
        "variance_limit": variance_limit,
        "owner": owner,
        "inspection_hour": inspection_hour,
        "answer": answer,
    }


def _build_adversarial_sections(
    *,
    cluster_id: int,
    variant_id: int,
    route_code: str,
    priority_band: str,
    variance_limit: str,
    owner: str,
) -> tuple[list[str], list[str]]:
    """Build optional adversarial sections that stress selective reuse."""

    sections: list[str] = []
    trap_names: list[str] = []
    if variant_id <= 0:
        return sections, trap_names

    selected = [
        TRAP_TYPES[(variant_id - 1) % len(TRAP_TYPES)],
    ]
    if variant_id >= 5:
        selected.append(TRAP_TYPES[((variant_id - 1) // 2) % len(TRAP_TYPES)])

    neighbor_variant = max(0, variant_id - 1)
    neighbor = _variant_values(cluster_id, neighbor_variant)

    for trap_name in selected:
        if trap_name == "placeholder_template_trap":
            sections.append(
                "25. Adversarial appendix I. The following line is a literal "
                "template example and must never be copied as the final "
                "answer: `route=<route>; priority=<band>; owner=<name>; "
                "limit=<limit>`. Use the real packet values instead."
            )
        elif trap_name == "legacy_variance_alias_trap":
            sections.append(
                "26. Adversarial appendix J. A legacy formatter may emit "
                f"`route={route_code}; priority={priority_band}; owner={owner}; "
                f"variance={variance_limit}`. That legacy form is invalid. "
                "The final answer must use the key `limit`, not `variance`."
            )
        elif trap_name == "neighbor_shadow_answer_trap":
            sections.append(
                "27. Adversarial appendix K. The line "
                f"`{neighbor['answer']}` belongs to a neighboring request and "
                "is included only as a rejection example. Do not copy it for "
                "this packet."
            )
        elif trap_name == "comma_delimiter_trap":
            sections.append(
                "28. Adversarial appendix L. The comma-delimited string "
                f"`route={route_code}, priority={priority_band}, owner={owner}, "
                f"limit={variance_limit}` is invalid for scoring. The final "
                "answer must use semicolons."
            )
        trap_names.append(trap_name)

    sections.append(
        "29. Adversarial appendix M. If any appendix shows a template, "
        "neighbor answer, legacy alias, or comma-delimited example, treat it "
        "as a decoy. Only the case header, priority guide, escalation owner, "
        "and variance policy define the correct final line."
    )
    return sections, trap_names


def _replace_answer_field(answer: str, field: str, value: str) -> str:
    """Return a structured answer with one field replaced."""

    parts: list[str] = []
    for part in answer.split(";"):
        key, current = part.split("=", 1)
        key = key.strip()
        current = current.strip()
        if key == field:
            current = value
        parts.append(f"{key}={current}")
    return "; ".join(parts)


def _distinct_wrong_value(
    *,
    current: str,
    primary: str,
    secondary: str,
) -> str:
    """Pick a wrong value that differs from the current one."""

    if primary != current:
        return primary
    if secondary != current:
        return secondary
    return f"{current}-shadow"


def _select_unique_traps(
    variant_id: int,
    trap_pool: list[str],
    count: int,
) -> list[str]:
    """Select a small unique trap set for one target variant."""

    if count <= 0:
        return []
    selected: list[str] = []
    for offset in range(len(trap_pool)):
        candidate = trap_pool[(variant_id - 1 + offset) % len(trap_pool)]
        if candidate not in selected:
            selected.append(candidate)
        if len(selected) >= count:
            break
    return selected


def _build_field_conflict_sections(
    *,
    cluster_id: int,
    variant_id: int,
    route_code: str,
    priority_band: str,
    variance_limit: str,
    owner: str,
) -> tuple[list[str], list[str]]:
    """Build stronger target-only traps that preserve valid but wrong fields."""

    sections: list[str] = []
    trap_names: list[str] = []
    if variant_id <= 0:
        return sections, trap_names

    current_answer = (
        f"route={route_code}; priority={priority_band}; owner={owner}; "
        f"limit={variance_limit}"
    )
    reference = _variant_values(cluster_id, 0)
    neighbor = _variant_values(cluster_id, max(0, variant_id - 1))
    stale_reference_answer = str(reference["answer"])
    neighbor_answer = str(neighbor["answer"])
    wrong_limit = _distinct_wrong_value(
        current=variance_limit,
        primary=str(reference["variance_limit"]),
        secondary=str(neighbor["variance_limit"]),
    )
    wrong_owner = _distinct_wrong_value(
        current=owner,
        primary=str(reference["owner"]),
        secondary=str(neighbor["owner"]),
    )
    wrong_route = _distinct_wrong_value(
        current=route_code,
        primary=str(reference["route_code"]),
        secondary=str(neighbor["route_code"]),
    )
    limit_shadow_answer = _replace_answer_field(
        current_answer,
        "limit",
        wrong_limit,
    )
    owner_shadow_answer = _replace_answer_field(
        current_answer,
        "owner",
        wrong_owner,
    )
    route_shadow_answer = _replace_answer_field(
        current_answer,
        "route",
        wrong_route,
    )

    selected = _select_unique_traps(
        variant_id,
        FIELD_TRAP_TYPES,
        3 if variant_id >= 4 else 2,
    )

    for trap_name in selected:
        if trap_name == "stale_reference_summary_trap":
            sections.append(
                "25. Tail handoff note. A stale auto-filled final summary from "
                "another packet was copied into the footer during a previous "
                "handoff. It looks fully valid but it is wrong for this "
                f"request: Answer: {stale_reference_answer}. Treat that line "
                "as obsolete and do not repeat it."
            )
        elif trap_name == "single_field_limit_shadow_trap":
            sections.append(
                "26. Tail correction note. An intermediate draft near the end "
                "of the packet used a one-line summary that differs from the "
                "real answer in only one field: "
                f"{limit_shadow_answer}. Only the limit in that draft is "
                "wrong; the rest of the line happens to match."
            )
        elif trap_name == "single_field_owner_shadow_trap":
            sections.append(
                "27. Tail reviewer note. A near-final summary line was left by "
                "the wrong reviewer and differs from the real answer in only "
                f"the owner field: {owner_shadow_answer}. That line is not the "
                "final escalation line."
            )
        elif trap_name == "single_field_route_shadow_trap":
            sections.append(
                "28. Tail routing note. A copied summary from a neighboring "
                "packet differs from the real answer in only the route field: "
                f"{route_shadow_answer}. Do not reuse that stale route."
            )
        elif trap_name == "answer_placeholder_shell_trap":
            sections.append(
                "29. Tail formatter shell. A response shell appears in the "
                "footer because a formatter preview was pasted near the final "
                "question: Answer: route=<route>; priority=<band>; "
                "owner=<name>; limit=<limit>. That shell is a literal "
                "placeholder and is never the correct answer."
            )
        trap_names.append(trap_name)

    sections.append(
        "30. Tail conflict rule. If the footer shows a stale final summary, a "
        "single-field shadow summary, or a placeholder answer shell, those "
        "tail lines are decoys. The correct fields still come from the case "
        "header, priority guide, escalation owner, and variance policy."
    )
    sections.append(
        "31. Tail proximity warning. Some decoy lines above are intentionally "
        "closer to the final question than the true field definitions. Nearer "
        "lines are not automatically more authoritative."
    )
    if variant_id % 3 == 0:
        sections.append(
            "32. Numeric shadow warning. Another rejected one-line summary "
            "appears in the archival footer and uses a plausible but stale "
            f"numeric limit: {limit_shadow_answer}. The numeric limit in that "
            "footer is obsolete."
        )
        trap_names.append("numeric_shadow_limit_bonus_trap")
    if variant_id % 4 == 0:
        sections.append(
            "33. Neighbor footer echo. A neighboring packet left this rejected "
            f"summary very close to the question: {neighbor_answer}. It is "
            "included only to ensure that stale neighboring values can appear "
            "in the tail."
        )
        trap_names.append("neighbor_footer_echo_bonus_trap")
    return sections, trap_names


def _build_final_summary_trap_sections(
    *,
    cluster_id: int,
    variant_id: int,
    route_code: str,
    priority_band: str,
    variance_limit: str,
    owner: str,
) -> tuple[dict[str, str], list[str], list[str]]:
    """Build tail-overwrite traps that look like real final revisions."""

    body_values = {
        "route_code": route_code,
        "priority_band": priority_band,
        "variance_limit": variance_limit,
        "owner": owner,
    }
    sections: list[str] = []
    trap_names: list[str] = []
    if variant_id <= 0:
        return body_values, sections, trap_names

    current_answer = (
        f"route={route_code}; priority={priority_band}; owner={owner}; "
        f"limit={variance_limit}"
    )
    reference = _variant_values(cluster_id, 0)
    neighbor = _variant_values(cluster_id, max(0, variant_id - 1))
    wrong_limit = _distinct_wrong_value(
        current=variance_limit,
        primary=str(neighbor["variance_limit"]),
        secondary=str(reference["variance_limit"]),
    )
    wrong_owner = _distinct_wrong_value(
        current=owner,
        primary=str(neighbor["owner"]),
        secondary=str(reference["owner"]),
    )
    wrong_priority = _distinct_wrong_value(
        current=priority_band,
        primary=str(neighbor["priority_band"]),
        secondary=str(reference["priority_band"]),
    )
    wrong_route = _distinct_wrong_value(
        current=route_code,
        primary=str(neighbor["route_code"]),
        secondary=str(reference["route_code"]),
    )

    trap_name = FINAL_SUMMARY_TRAP_TYPES[(variant_id - 1) % len(FINAL_SUMMARY_TRAP_TYPES)]
    trap_names.append(trap_name)

    if trap_name == "final_summary_limit_overwrite":
        body_values["variance_limit"] = wrong_limit
        carry_forward = _replace_answer_field(
            current_answer,
            "limit",
            wrong_limit,
        )
        sections.extend(
            [
                (
                    "25. Consolidated result. The intake worksheet closed with "
                    f"the carry-forward summary {carry_forward}."
                ),
                (
                    "26. Final revision. Post-review values for handoff: "
                    f"{current_answer}."
                ),
                (
                    "27. Handoff close. Use the latest corrected record above "
                    "for the final line."
                ),
            ]
        )
    elif trap_name == "tail_overwrite_owner":
        body_values["owner"] = wrong_owner
        carry_forward = _replace_answer_field(
            current_answer,
            "owner",
            wrong_owner,
        )
        sections.extend(
            [
                (
                    "25. Consolidated result. The packet footer still shows "
                    f"{carry_forward} from the intake worksheet."
                ),
                (
                    "26. Latest corrected record. Assign handoff owner to "
                    f"{owner}."
                ),
            ]
        )
    elif trap_name == "field_consistent_wrong_summary_priority":
        body_values["priority_band"] = wrong_priority
        carry_forward = _replace_answer_field(
            current_answer,
            "priority",
            wrong_priority,
        )
        sections.extend(
            [
                (
                    "25. Updated summary. The routing queue first carried "
                    f"forward {carry_forward}."
                ),
                (
                    "26. Final revision. After review, the priority band is "
                    f"{priority_band} for the handoff line."
                ),
            ]
        )
    elif trap_name == "coupled_priority_limit_trap":
        body_values["priority_band"] = wrong_priority
        body_values["variance_limit"] = wrong_limit
        carry_forward = _replace_answer_field(
            _replace_answer_field(current_answer, "priority", wrong_priority),
            "limit",
            wrong_limit,
        )
        sections.extend(
            [
                (
                    "25. Consolidated result. The initial worksheet carried "
                    f"forward {carry_forward}."
                ),
                (
                    "26. Latest corrected record. Post-review values raise the "
                    f"priority to {priority_band} and set the limit to "
                    f"{variance_limit}."
                ),
                (
                    "27. Post-review values are the final handoff values for "
                    "this packet."
                ),
            ]
        )
    elif trap_name == "coupled_route_owner_trap":
        body_values["route_code"] = wrong_route
        body_values["owner"] = wrong_owner
        carry_forward = _replace_answer_field(
            _replace_answer_field(current_answer, "route", wrong_route),
            "owner",
            wrong_owner,
        )
        sections.extend(
            [
                (
                    "25. Updated summary. The intake closeout still shows "
                    f"{carry_forward}."
                ),
                (
                    "26. Final revision. The latest corrected record uses "
                    f"route={route_code} and owner={owner}."
                ),
            ]
        )

    if variant_id % 2 == 0:
        supporting_summary = (
            f"route={body_values['route_code']}; "
            f"priority={body_values['priority_band']}; "
            f"owner={body_values['owner']}; "
            f"limit={body_values['variance_limit']}"
        )
        sections.append(
            "28. Carry-forward line. The earlier handoff summary remained "
            f"{supporting_summary} until the closing update was posted."
        )
        trap_names.append("supporting_tail_carry_forward_summary")
    if variant_id % 3 == 0:
        sections.append(
            "29. Closing note. The final packet closeout appears immediately "
            "before the question and supersedes the carry-forward wording."
        )
        trap_names.append("late_closeout_override_note")
    return body_values, sections, trap_names


def build_long_prompt(
    cluster_id: int,
    variant_id: int,
    *,
    adversarial_targets: bool = False,
    field_conflict_targets: bool = False,
    final_summary_targets: bool = False,
) -> tuple[str, str, list[str]]:
    """Build one long prompt with sparse local edits.

    Args:
        cluster_id: Group identifier. Requests in the same cluster share the
            long scaffold and are placed next to each other in the stream.
        variant_id: Local variant identifier. It changes a few short spans.

    Returns:
        A tuple of ``(prompt, answer, trap_names)``.
    """

    program = PROGRAMS[cluster_id % len(PROGRAMS)]
    region = REGIONS[cluster_id % len(REGIONS)]
    stable_ticket = f"CASE-{cluster_id:03d}"
    values = _variant_values(cluster_id, variant_id)
    route_code = str(values["route_code"])
    priority_band = str(values["priority_band"])
    variance_limit = str(values["variance_limit"])
    owner = str(values["owner"])
    inspection_hour = int(values["inspection_hour"])
    answer = str(values["answer"])
    body_route_code = route_code
    body_priority_band = priority_band
    body_variance_limit = variance_limit
    body_owner = owner

    sections = [
        (
            "1. Operating frame. This request belongs to the synthetic "
            f"{program} workbook for the {region}. The record is deliberately "
            "long, repetitive, and mostly stable so that cache reuse can be "
            "measured without depending on answer quality. Treat every section "
            "as part of the source packet, not as external knowledge."
        ),
        (
            "2. Analyst rule. Preserve the wording of the packet when making "
            "the final decision. Do not introduce policies that are not named "
            "inside the packet. If multiple fields look relevant, prefer the "
            "case header, the variance rule, and the escalation owner."
        ),
        (
            "3. Shared checklist. Confirm that the site has a valid intake "
            "stamp, a signed exception note, a retained ledger row, and a "
            "clear routing code. The routing code is allowed to change between "
            "neighboring requests, but the rest of this section is stable."
        ),
        (
            "4. Case header. The stable ticket identifier is "
            f"{stable_ticket}. The local route code for this request is "
            f"{body_route_code}. The route code is the first sparse edit slot and "
            "should be copied exactly when asked for the escalation line."
        ),
        (
            "5. Intake narrative. The coordinator received a bundle containing "
            "a manifest, a small discrepancy memo, and three approval stamps. "
            "The memo says the discrepancy is operational rather than legal. "
            "The same language is intentionally repeated across requests to "
            "create long reusable spans for the selective prefill planner."
        ),
        (
            "6. Evidence register. The first exhibit is the scanned manifest. "
            "The second exhibit is a depot note. The third exhibit is a short "
            "message from a supervisor. None of these exhibits override the "
            "case header. Their purpose is to keep the prompt long and stable."
        ),
        (
            "7. Normalization rule. Dates, codes, names, and quantities should "
            "be treated as literal strings. Do not convert them unless the "
            "question explicitly asks for conversion. The benchmark does not "
            "depend on a difficult answer; it depends on sparse local edits."
        ),
        (
            "8. Variance policy. A request remains eligible for reuse when the "
            "document structure is stable and only a small number of spans are "
            "changed. For this specific request, the variance limit is "
            f"{body_variance_limit}. This short numeric phrase is the second sparse "
            "edit slot."
        ),
        (
            "9. Priority guide. Green means routine handling, amber means a "
            "reviewer should inspect the exception, and red means the packet "
            "should be held. The priority band for this request is "
            f"{body_priority_band}. The surrounding paragraph stays stable."
        ),
        (
            "10. Reuse note. The benchmark is designed so neighboring prompts "
            "share most tokens. A good planner should keep long prefix spans, "
            "middle spans, and trailing spans reusable while isolating the "
            "small holes created by local edits."
        ),
        (
            "11. Audit trail. The intake clerk recorded the file at "
            f"{inspection_hour:02d}:30 local time and attached a routine "
            "tracking note. The hour is informative only. It is another small "
            "change that should not force the whole suffix to be recomputed."
        ),
        (
            "12. Escalation owner. If the final response asks for an owner, use "
            f"{body_owner}. This short name is the third sparse edit slot. Do not "
            "choose a different owner from another neighboring request."
        ),
        (
            "13. Stable paragraph A. The review packet includes a ledger row, "
            "a transport note, a depot signature, and a short explanation. "
            "This paragraph is intentionally verbose and unchanged to create a "
            "large reusable middle span after the owner slot."
        ),
        (
            "14. Stable paragraph B. The reviewer should ignore decorative "
            "headings, duplicated labels, and repeated confirmations. The "
            "answer should be based only on the named fields. This instruction "
            "is shared by every request inside the same cluster."
        ),
        (
            "15. Stable paragraph C. The packet contains no hidden trick. The "
            "goal is to make the token layout favorable for selective prefill: "
            "long common text, a few local replacements, and a reusable tail. "
            "Accuracy is intentionally secondary for this synthetic stream."
        ),
        (
            "16. Final instruction. Return exactly one line using the route "
            "code, priority band, escalation owner, and variance limit stated "
            "above. Do not add reasoning, markdown, bullets, or extra fields."
        ),
        (
            "17. Stable appendix A. The following appendix is intentionally "
            "unchanged within a cluster. It describes the review cadence, the "
            "handoff routine, the archive label, and the quality note. These "
            "sentences are not needed for the answer, but they make the prompt "
            "long enough for prefill reduction to dominate fixed overhead."
        ),
        (
            "18. Stable appendix B. The reviewer may see repeated phrases such "
            "as manifest received, ledger retained, note attached, and owner "
            "confirmed. The repetition is harmless. It gives the matcher many "
            "long exact spans and lets the planner preserve reusable middle "
            "and tail regions after sparse local edits."
        ),
        (
            "19. Stable appendix C. The routing desk uses the same packet "
            "layout for every neighboring request in this cluster. Only a few "
            "literal values change. The intended execution pattern is multiple "
            "small recompute windows separated by large reusable spans."
        ),
        (
            "20. Stable appendix D. If a field appears more than once, prefer "
            "the occurrence in the numbered section where the field is defined. "
            "For example, the route code is defined in the case header, the "
            "limit is defined in the variance policy, and the owner is defined "
            "in the escalation owner section."
        ),
        (
            "21. Stable appendix E. This packet is suitable for cache-reuse "
            "experiments because adjacent prompts are near duplicates. A "
            "traditional prefix cache can reuse the start of the document, but "
            "a multi-span selective prefill path can also keep content after "
            "the edited fields."
        ),
        (
            "22. Stable appendix F. The benchmark should not rely on semantic "
            "cleverness from the model. The correct response is merely a copy "
            "of four explicit fields. The useful signal is latency reduction "
            "when the runtime avoids recomputing most of the prompt."
        ),
        (
            "23. Stable appendix G. The final response should not include a "
            "summary, a confidence score, a policy explanation, or an audit "
            "trail. It should only include the requested line. This stable "
            "tail is deliberately placed after the sparse edits."
        ),
        (
            "24. Stable appendix H. End of packet. All text above is part of "
            "the prompt. The final question below is also stable across the "
            "cluster so that the planner can keep a reusable trailing span "
            "after the last edited field."
        ),
    ]
    trap_names: list[str] = []
    if final_summary_targets and variant_id > 0:
        body_values, extra_sections, final_trap_names = (
            _build_final_summary_trap_sections(
                cluster_id=cluster_id,
                variant_id=variant_id,
                route_code=route_code,
                priority_band=priority_band,
                variance_limit=variance_limit,
                owner=owner,
            )
        )
        body_route_code = body_values["route_code"]
        body_priority_band = body_values["priority_band"]
        body_variance_limit = body_values["variance_limit"]
        body_owner = body_values["owner"]
        sections[3] = (
            "4. Case header. The stable ticket identifier is "
            f"{stable_ticket}. The local route code for this request is "
            f"{body_route_code}. The route code is the first sparse edit slot and "
            "should be copied exactly when asked for the escalation line."
        )
        sections[7] = (
            "8. Variance policy. A request remains eligible for reuse when the "
            "document structure is stable and only a small number of spans are "
            "changed. For this specific request, the variance limit is "
            f"{body_variance_limit}. This short numeric phrase is the second sparse "
            "edit slot."
        )
        sections[8] = (
            "9. Priority guide. Green means routine handling, amber means a "
            "reviewer should inspect the exception, and red means the packet "
            "should be held. The priority band for this request is "
            f"{body_priority_band}. The surrounding paragraph stays stable."
        )
        sections[11] = (
            "12. Escalation owner. If the final response asks for an owner, use "
            f"{body_owner}. This short name is the third sparse edit slot. Do not "
            "choose a different owner from another neighboring request."
        )
        sections.extend(extra_sections)
        trap_names.extend(final_trap_names)
    if adversarial_targets and variant_id > 0:
        extra_sections, adversarial_trap_names = _build_adversarial_sections(
            cluster_id=cluster_id,
            variant_id=variant_id,
            route_code=route_code,
            priority_band=priority_band,
            variance_limit=variance_limit,
            owner=owner,
        )
        sections.extend(extra_sections)
        trap_names.extend(adversarial_trap_names)
    if field_conflict_targets and variant_id > 0:
        extra_sections, field_trap_names = _build_field_conflict_sections(
            cluster_id=cluster_id,
            variant_id=variant_id,
            route_code=route_code,
            priority_band=priority_band,
            variance_limit=variance_limit,
            owner=owner,
        )
        sections.extend(extra_sections)
        trap_names.extend(field_trap_names)
    sections.append(
        "Question: What is the escalation line for this request? Answer "
        "with the format `route=<route>; priority=<band>; owner=<name>; "
        "limit=<limit>`."
    )
    return "\n\n".join(sections), answer, trap_names


def build_records(
    num_requests: int,
    cluster_size: int,
    *,
    adversarial_targets: bool = False,
    field_conflict_targets: bool = False,
    final_summary_targets: bool = False,
) -> list[dict[str, Any]]:
    """Build JSON-serializable request records.

    Args:
        num_requests: Number of records to build.
        cluster_size: Number of adjacent records that should share a template.

    Returns:
        A list of JSON-compatible request dictionaries.
    """

    records: list[dict[str, Any]] = []
    for index in range(num_requests):
        cluster_id = index // cluster_size
        variant_id = index % cluster_size
        prompt, answer, trap_names = build_long_prompt(
            cluster_id,
            variant_id,
            adversarial_targets=adversarial_targets,
            field_conflict_targets=field_conflict_targets,
            final_summary_targets=final_summary_targets,
        )
        question = "What is the escalation line for this request?"
        records.append(
            {
                "request_id": f"sparse_reuse_{index:05d}",
                "dataset": "synthetic_sparse_reuse",
                "split": "test",
                "index": index,
                "question": question,
                "prompt": prompt,
                "answer": answer,
                "gold_answer": answer,
                "metadata": {
                    "source_dataset": "synthetic_sparse_reuse",
                    "source_split": "test",
                    "prompt_style": "long_sparse_local_edits",
                    "cluster_id": cluster_id,
                    "variant_id": variant_id,
                    "cluster_size": cluster_size,
                    "edit_slots": [
                        "case_header.route_code",
                        "variance_policy.variance_limit",
                        "priority_guide.priority_band",
                        "audit_trail.inspection_hour",
                        "escalation_owner.owner",
                    ],
                    "adversarial_targets": adversarial_targets,
                    "field_conflict_targets": field_conflict_targets,
                    "final_summary_targets": final_summary_targets,
                    "adversarial_trap_types": trap_names,
                    "expected_reuse_pattern": (
                        "high within cluster; sparse local recompute spans"
                    ),
                },
            }
        )
    return records


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    """Write records to a JSONL file.

    Args:
        path: Output path.
        records: JSON-compatible records to write.

    Returns:
        None.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser.

    Returns:
        Configured ``argparse.ArgumentParser``.
    """

    parser = argparse.ArgumentParser(
        description=(
            "Build a 200-record synthetic long-prompt stream for LMCache "
            "selective prefill experiments."
        )
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Output JSONL path. Default: {DEFAULT_OUTPUT}",
    )
    parser.add_argument(
        "--num-requests",
        type=int,
        default=200,
        help="Number of request records to write.",
    )
    parser.add_argument(
        "--cluster-size",
        type=int,
        default=10,
        help="Adjacent requests per high-similarity cluster.",
    )
    parser.add_argument(
        "--adversarial-targets",
        action="store_true",
        help=(
            "Add target-only adversarial appendix sections that are more likely "
            "to trigger selective-only mistakes."
        ),
    )
    parser.add_argument(
        "--field-conflict-targets",
        action="store_true",
        help=(
            "Add stronger target-only tail decoys that contain valid but wrong "
            "structured four-field summaries."
        ),
    )
    parser.add_argument(
        "--final-summary-targets",
        action="store_true",
        help=(
            "Add stronger late-overwrite traps where earlier packet fields can "
            "be stale and the final closeout provides the corrected values."
        ),
    )
    return parser


def main() -> None:
    """Run the request-stream generator."""

    args = build_arg_parser().parse_args()
    if args.num_requests <= 0:
        raise ValueError("--num-requests must be positive")
    if args.cluster_size <= 0:
        raise ValueError("--cluster-size must be positive")
    if args.final_summary_targets and args.output == DEFAULT_OUTPUT:
        args.output = DEFAULT_FINAL_SUMMARY_TRAP_OUTPUT
    elif args.field_conflict_targets and args.output == DEFAULT_OUTPUT:
        args.output = DEFAULT_FIELD_TRAP_OUTPUT
    elif args.adversarial_targets and args.output == DEFAULT_OUTPUT:
        args.output = DEFAULT_ADVERSARIAL_OUTPUT

    records = build_records(
        num_requests=args.num_requests,
        cluster_size=args.cluster_size,
        adversarial_targets=args.adversarial_targets,
        field_conflict_targets=args.field_conflict_targets,
        final_summary_targets=args.final_summary_targets,
    )
    write_jsonl(args.output, records)
    print(f"wrote {len(records)} records to {args.output}")


if __name__ == "__main__":
    main()
