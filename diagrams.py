from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections import defaultdict, deque
from typing import Any, Literal

from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field

DiagramType = Literal["flowchart", "architecture"]
NodeKind = Literal[
    "user", "process", "service", "database", "queue", "external", "decision", "storage"
]
AwsService = Literal[
    "api_gateway",
    "lambda",
    "s3",
    "dynamodb",
    "sqs",
    "sns",
    "rds",
    "transcribe",
    "translate",
    "comprehend",
    "cloudwatch",
    "ec2",
    "ecs",
    "eks",
    "cloudfront",
    "eventbridge",
    "step_functions",
]
GroupKind = Literal["aws_cloud", "vpc", "subnet", "availability_zone", "region"]


class DiagramNode(BaseModel):
    id: str = Field(pattern=r"^[a-zA-Z0-9_-]+$", max_length=32)
    label: str = Field(min_length=1, max_length=70)
    kind: NodeKind
    details: str = Field(default="", max_length=180)
    aws_service: AwsService | None = None
    group_id: str | None = None


class DiagramGroup(BaseModel):
    id: str = Field(pattern=r"^[a-zA-Z0-9_-]+$", max_length=32)
    label: str = Field(min_length=1, max_length=70)
    kind: GroupKind
    parent_id: str | None = None


class DiagramEdge(BaseModel):
    source: str
    target: str
    label: str = Field(default="", max_length=50)


class DiagramSpec(BaseModel):
    title: str = Field(min_length=1, max_length=100)
    nodes: list[DiagramNode] = Field(min_length=2, max_length=18)
    edges: list[DiagramEdge] = Field(max_length=30)
    provider: Literal["generic", "aws"] = "generic"
    groups: list[DiagramGroup] = Field(default_factory=list, max_length=8)


def validate_diagram(spec: DiagramSpec) -> None:
    node_ids = [node.id for node in spec.nodes]
    group_ids = [group.id for group in spec.groups]
    all_ids = node_ids + group_ids
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("Diagram node and group IDs must be unique.")
    known_ids = set(node_ids)
    known_group_ids = set(group_ids)
    groups_by_id = {group.id: group for group in spec.groups}
    for group in spec.groups:
        if group.parent_id is not None and group.parent_id not in known_group_ids:
            raise ValueError("Every group parent must reference an existing group.")
        ancestors = set()
        parent_id = group.parent_id
        while parent_id is not None:
            if parent_id == group.id or parent_id in ancestors:
                raise ValueError("Diagram group hierarchy cannot contain cycles.")
            ancestors.add(parent_id)
            parent_id = groups_by_id[parent_id].parent_id
    for node in spec.nodes:
        if node.group_id is not None and node.group_id not in known_group_ids:
            raise ValueError("Every node group must reference an existing group.")
    for edge in spec.edges:
        if edge.source not in known_ids or edge.target not in known_ids:
            raise ValueError("Every connection must reference an existing node.")
        if edge.source == edge.target:
            raise ValueError("A connection cannot point back to the same node.")


def layout_diagram(spec: DiagramSpec) -> dict[str, Any]:
    validate_diagram(spec)
    node_order = {node.id: index for index, node in enumerate(spec.nodes)}
    outgoing: dict[str, list[str]] = defaultdict(list)
    incoming_count = dict.fromkeys(node_order, 0)
    for edge in spec.edges:
        outgoing[edge.source].append(edge.target)
        incoming_count[edge.target] += 1

    ranks = dict.fromkeys(node_order, 0)
    ready = deque(node_id for node_id in node_order if incoming_count[node_id] == 0)
    placed: set[str] = set()
    while ready:
        current = ready.popleft()
        placed.add(current)
        for target in outgoing[current]:
            ranks[target] = max(ranks[target], ranks[current] + 1)
            incoming_count[target] -= 1
            if incoming_count[target] == 0:
                ready.append(target)

    cycle_rank = max(ranks.values(), default=0) + 1
    for node_id in node_order:
        if node_id not in placed:
            ranks[node_id] = cycle_rank

    columns: dict[int, list[DiagramNode]] = defaultdict(list)
    for node in spec.nodes:
        columns[ranks[node.id]].append(node)
    max_rows = max((len(column) for column in columns.values()), default=1)
    node_width = 184
    node_height = 100
    column_gap = 104
    row_gap = 74
    margin_x = 64
    margin_y = 64
    max_column = max(columns, default=0)
    width = max(
        720, margin_x * 2 + (max_column + 1) * node_width + max_column * column_gap
    )
    height = max(420, margin_y * 2 + max_rows * node_height + (max_rows - 1) * row_gap)

    positioned = []
    for rank in sorted(columns):
        column = columns[rank]
        block_height = len(column) * node_height + max(0, len(column) - 1) * row_gap
        start_y = max(margin_y, (height - block_height) // 2)
        for row, node in enumerate(column):
            positioned.append(
                {
                    **node.model_dump(),
                    "x": margin_x + rank * (node_width + column_gap),
                    "y": start_y + row * (node_height + row_gap),
                    "width": node_width,
                    "height": node_height,
                }
            )
    positioned.sort(key=lambda node: node_order[node["id"]])
    positioned_by_id = {node["id"]: node for node in positioned}
    groups_by_id = {group.id: group for group in spec.groups}

    def group_depth(group: DiagramGroup) -> int:
        depth = 0
        parent_id = group.parent_id
        while parent_id is not None:
            depth += 1
            parent_id = groups_by_id[parent_id].parent_id
        return depth

    positioned_groups: dict[str, dict[str, Any]] = {}
    for group in sorted(spec.groups, key=group_depth, reverse=True):
        members = [node for node in positioned if node.get("group_id") == group.id]
        members.extend(
            box
            for child_id, box in positioned_groups.items()
            if groups_by_id[child_id].parent_id == group.id
        )
        if not members:
            continue
        left = min(member["x"] for member in members) - 26
        top = min(member["y"] for member in members) - 44
        right = max(member["x"] + member["width"] for member in members) + 26
        bottom = max(member["y"] + member["height"] for member in members) + 26
        positioned_groups[group.id] = {
            **group.model_dump(),
            "x": left,
            "y": top,
            "width": right - left,
            "height": bottom - top,
        }
    positioned_group_list = sorted(
        positioned_groups.values(),
        key=lambda group: group_depth(groups_by_id[group["id"]]),
    )
    width = max(
        width,
        max(
            (group["x"] + group["width"] + 40 for group in positioned_group_list),
            default=width,
        ),
    )
    height = max(
        height,
        max(
            (group["y"] + group["height"] + 40 for group in positioned_group_list),
            default=height,
        ),
    )
    return {
        "title": spec.title,
        "nodes": positioned,
        "groups": positioned_group_list,
        "edges": [edge.model_dump() for edge in spec.edges],
        "provider": spec.provider,
        "width": width,
        "height": height,
    }


FLOW_SHAPES = {
    "user": "ellipse",
    "process": "rounded=1;arcSize=12",
    "service": "rounded=1;arcSize=12",
    "database": "shape=cylinder3;boundedLbl=1;backgroundOutline=1",
    "queue": "shape=parallelogram",
    "external": "shape=hexagon",
    "decision": "rhombus",
    "storage": "shape=cylinder3;boundedLbl=1;backgroundOutline=1",
}

C4_SHAPES = {
    "user": "shape=mxgraph.c4.person",
    "process": "shape=mxgraph.c4.component",
    "service": "shape=mxgraph.c4.container",
    "database": "shape=mxgraph.c4.database",
    "queue": "shape=mxgraph.c4.container",
    "external": "shape=mxgraph.c4.external_system",
    "decision": "rhombus",
    "storage": "shape=mxgraph.c4.database",
}

KIND_COLORS = {
    "user": ("#e6f0e9", "#527b61"),
    "process": ("#e9f0e9", "#567d63"),
    "service": ("#e6eef4", "#587d98"),
    "database": ("#f5eadd", "#ad7a3d"),
    "queue": ("#f4eddd", "#a68a48"),
    "external": ("#f5e8e4", "#b36d59"),
    "decision": ("#f1e8f3", "#966f9a"),
    "storage": ("#e8edf1", "#6e8498"),
}

AWS_SHAPES = {
    "api_gateway": "mxgraph.aws4.api_gateway",
    "lambda": "mxgraph.aws4.lambda",
    "s3": "mxgraph.aws4.s3",
    "dynamodb": "mxgraph.aws4.dynamodb",
    "sqs": "mxgraph.aws4.sqs",
    "sns": "mxgraph.aws4.sns",
    "rds": "mxgraph.aws4.rds",
    "transcribe": "mxgraph.aws4.transcribe",
    "translate": "mxgraph.aws4.translate",
    "comprehend": "mxgraph.aws4.comprehend",
    "cloudwatch": "mxgraph.aws4.cloudwatch",
    "ec2": "mxgraph.aws4.ec2",
    "ecs": "mxgraph.aws4.ecs",
    "eks": "mxgraph.aws4.eks",
    "cloudfront": "mxgraph.aws4.cloudfront",
    "eventbridge": "mxgraph.aws4.eventbridge",
    "step_functions": "mxgraph.aws4.step_functions",
}

GROUP_STYLES = {
    "aws_cloud": "rounded=1;dashed=1;strokeColor=#232F3E;fillColor=#F8FAFC;fillOpacity=18;",
    "region": "rounded=1;dashed=1;strokeColor=#5D7489;fillColor=#F0F5F9;fillOpacity=24;",
    "vpc": "rounded=1;dashed=1;strokeColor=#147EAE;fillColor=#E9F5FB;fillOpacity=34;",
    "availability_zone": "rounded=1;dashed=1;strokeColor=#7E94A6;fillColor=#F5F8FA;fillOpacity=26;",
    "subnet": "rounded=1;dashed=1;strokeColor=#5C9BBD;fillColor=#F7FBFD;fillOpacity=32;",
}


def to_drawio_xml(diagram: dict[str, Any], diagram_type: DiagramType) -> str:
    mxfile = ET.Element(
        "mxfile",
        {
            "host": "app.diagrams.net",
            "modified": "2026-11-09T00:00:00.000Z",
            "agent": "Fieldnote Diagram Studio",
            "version": "24.7.17",
            "type": "device",
        },
    )
    diagram_element = ET.SubElement(
        mxfile,
        "diagram",
        {"id": "fieldnote-diagram", "name": diagram["title"]},
    )
    model = ET.SubElement(
        diagram_element,
        "mxGraphModel",
        {
            "dx": str(diagram["width"]),
            "dy": str(diagram["height"]),
            "grid": "1",
            "gridSize": "10",
            "guides": "1",
            "tooltips": "1",
            "connect": "1",
            "arrows": "1",
            "fold": "1",
            "page": "1",
            "pageScale": "1",
            "pageWidth": str(max(diagram["width"], 1169)),
            "pageHeight": str(max(diagram["height"], 827)),
            "math": "0",
            "shadow": "0",
        },
    )
    root = ET.SubElement(model, "root")
    ET.SubElement(root, "mxCell", {"id": "0"})
    ET.SubElement(root, "mxCell", {"id": "1", "parent": "0"})
    shapes = C4_SHAPES if diagram_type == "architecture" else FLOW_SHAPES

    group_by_id = {group["id"]: group for group in diagram.get("groups", [])}
    for group in diagram.get("groups", []):
        parent_id = group.get("parent_id") or "1"
        parent = group_by_id.get(parent_id)
        parent_x = parent["x"] if parent else 0
        parent_y = parent["y"] if parent else 0
        style = (
            f"{GROUP_STYLES[group['kind']]}html=1;whiteSpace=wrap;"
            "fontColor=#34485A;fontSize=14;fontStyle=1;align=left;"
            "verticalAlign=top;spacingLeft=12;spacingTop=9;container=1;"
            "collapsible=0;recursiveResize=0;connectable=0;"
        )
        cell = ET.SubElement(
            root,
            "mxCell",
            {
                "id": group["id"],
                "value": group["label"],
                "style": style,
                "vertex": "1",
                "parent": parent_id,
            },
        )
        ET.SubElement(
            cell,
            "mxGeometry",
            {
                "x": str(group["x"] - parent_x),
                "y": str(group["y"] - parent_y),
                "width": str(group["width"]),
                "height": str(group["height"]),
                "as": "geometry",
            },
        )

    for node in diagram["nodes"]:
        fill, stroke = KIND_COLORS[node["kind"]]
        if diagram.get("provider") == "aws" and node.get("aws_service"):
            style = (
                f"shape={AWS_SHAPES[node['aws_service']]};verticalLabelPosition=bottom;"
                "verticalAlign=top;aspect=fixed;html=1;whiteSpace=wrap;"
                f"fillColor={fill};strokeColor={stroke};fontColor=#232F3E;"
                "fontSize=12;fontStyle=1;spacing=6;"
            )
        else:
            style = (
                f"{shapes[node['kind']]};whiteSpace=wrap;html=1;"
                f"fillColor={fill};strokeColor={stroke};fontColor=#24352c;"
                "fontSize=14;fontStyle=1;align=center;verticalAlign=middle;"
                "spacing=10;"
            )
        parent_id = node.get("group_id") or "1"
        parent = group_by_id.get(parent_id)
        parent_x = parent["x"] if parent else 0
        parent_y = parent["y"] if parent else 0
        cell = ET.SubElement(
            root,
            "mxCell",
            {
                "id": node["id"],
                "value": node["label"],
                "style": style,
                "vertex": "1",
                "parent": parent_id,
            },
        )
        ET.SubElement(
            cell,
            "mxGeometry",
            {
                "x": str(node["x"] - parent_x),
                "y": str(node["y"] - parent_y),
                "width": str(node["width"]),
                "height": str(node["height"]),
                "as": "geometry",
            },
        )

    for index, edge in enumerate(diagram["edges"], start=1):
        cell = ET.SubElement(
            root,
            "mxCell",
            {
                "id": f"edge-{index}",
                "value": edge["label"],
                "style": (
                    "edgeStyle=orthogonalEdgeStyle;rounded=1;orthogonalLoop=1;"
                    "jettySize=auto;html=1;endArrow=block;endFill=1;"
                    "strokeColor=#71877a;fontColor=#57685d;fontSize=11;"
                ),
                "edge": "1",
                "parent": "1",
                "source": edge["source"],
                "target": edge["target"],
            },
        )
        ET.SubElement(cell, "mxGeometry", {"relative": "1", "as": "geometry"})

    ET.indent(mxfile, space="  ")
    return ET.tostring(mxfile, encoding="unicode", xml_declaration=True)


def generate_diagram(
    description: str, diagram_type: DiagramType, llm: Any
) -> dict[str, Any]:
    parser = PydanticOutputParser(pydantic_object=DiagramSpec)
    prompt = (
        "Create a clear, practical diagram from this solution description. "
        f"Diagram style: {diagram_type}. Description: {description}\n"
        "Use 4 to 12 nodes where possible, short labels, meaningful connections, "
        "and only these node kinds: user, process, service, database, queue, "
        "external, decision, storage. For an architecture diagram, distinguish "
        "users, external systems, services, queues, and data stores. For a "
        "flowchart, include decision nodes when useful. If the description names "
        "AWS or Amazon services, set provider to aws, use the matching aws_service "
        "icon ID when possible, and add an AWS Cloud group. If it mentions a VPC, "
        "make it a visible group box containing its AWS resources; add subnet or "
        "availability-zone groups when described, nested inside the VPC. Keep "
        "users and external services outside those boundaries unless the description "
        "says otherwise. Use aws_service IDs from: "
        f"{', '.join(AWS_SHAPES)}. Return only the schema.\n"
        f"{parser.get_format_instructions()}"
    )
    response = llm.invoke(prompt)
    spec = parser.parse(response.text)
    description_mentions_aws = bool(
        re.search(
            r"\b(AWS|Amazon Web Services|VPC|Lambda|S3|DynamoDB|SQS|SNS)\b",
            description,
            re.I,
        )
    )
    if diagram_type == "architecture" and (
        description_mentions_aws or spec.provider == "aws"
    ):
        _apply_aws_defaults(spec, description)
    validate_diagram(spec)
    diagram = layout_diagram(spec)
    diagram["type"] = diagram_type
    diagram["drawio_xml"] = to_drawio_xml(diagram, diagram_type)
    return diagram


def _apply_aws_defaults(spec: DiagramSpec, description: str) -> None:
    spec.provider = "aws"
    group_ids = {group.id for group in spec.groups}
    cloud = next((group for group in spec.groups if group.kind == "aws_cloud"), None)
    if cloud is None:
        cloud_id = "aws-cloud" if "aws-cloud" not in group_ids else "aws-cloud-root"
        cloud = DiagramGroup(id=cloud_id, label="AWS Cloud", kind="aws_cloud")
        spec.groups.insert(0, cloud)

    has_vpc = bool(re.search(r"\bVPC\b", description, re.I))
    vpc = next((group for group in spec.groups if group.kind == "vpc"), None)
    if has_vpc and vpc is None:
        vpc_id = "vpc" if "vpc" not in group_ids else "aws-vpc"
        vpc = DiagramGroup(id=vpc_id, label="VPC", kind="vpc", parent_id=cloud.id)
        spec.groups.append(vpc)

    for group in spec.groups:
        if group.id != cloud.id and group.parent_id is None:
            group.parent_id = cloud.id
    if vpc is not None and vpc.parent_id is None:
        vpc.parent_id = cloud.id

    for node in spec.nodes:
        if node.aws_service is None:
            node.aws_service = _infer_aws_service(f"{node.label} {node.details}")
        if node.group_id is not None:
            continue
        if node.kind in {"user", "external"}:
            continue
        node.group_id = vpc.id if vpc is not None else cloud.id


def _infer_aws_service(text: str) -> AwsService | None:
    lowered = text.casefold()
    aliases: tuple[tuple[AwsService, tuple[str, ...]], ...] = (
        ("api_gateway", ("api gateway", "apigateway")),
        ("lambda", ("lambda",)),
        ("s3", ("s3", "simple storage service")),
        ("dynamodb", ("dynamodb",)),
        ("sqs", ("sqs", "simple queue service")),
        ("sns", ("sns", "simple notification service")),
        ("rds", ("rds", "postgresql", "mysql")),
        ("transcribe", ("transcribe",)),
        ("translate", ("translate",)),
        ("comprehend", ("comprehend",)),
        ("cloudwatch", ("cloudwatch",)),
        ("ec2", ("ec2",)),
        ("ecs", ("ecs",)),
        ("eks", ("eks",)),
        ("cloudfront", ("cloudfront",)),
        ("eventbridge", ("eventbridge",)),
        ("step_functions", ("step functions", "stepfunctions")),
    )
    for service, terms in aliases:
        if any(term in lowered for term in terms):
            return service
    return None


def safe_download_name(title: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", title.casefold()).strip("-")
    return f"{slug or 'diagram'}.drawio"
