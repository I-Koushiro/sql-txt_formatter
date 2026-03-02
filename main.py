from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Iterable, List, Optional, Sequence, Tuple


class TokenKind(Enum):
    """Token kinds for a simple SQL tokenizer."""
    WORD = auto()
    STRING = auto()
    SYMBOL = auto()      # e.g. ( ) , ; .
    OPERATOR = auto()    # e.g. = <> <= >= != + - * /
    NUMBER = auto()


@dataclass(frozen=True)
class Token:
    """A token with kind and original text."""
    kind: TokenKind
    text: str


@dataclass(frozen=True)
class LayoutConfig:
    """
    Layout configuration. Change values here to change formatting without code changes.

    Key points:
    - indent_width: indentation spaces per nesting level (stack-managed)
    - clause_columns: fixed start column for clause keywords within a block
    - select_item_column: start column for SELECT items (aligned vertically)
    - where_condition_column: start column for WHERE conditions (AND/OR aligned)
    - cte_name_column: start column for CTE name lines after WITH
    - cte_as_column: column where "AS" should appear (optional alignment)
    - union_column: start column for UNION / UNION ALL line
    - case_*: columns/indent within a SELECT item for CASE formatting
    """
    indent_width: int = 11

    clause_columns: dict[str, int] = field(default_factory=lambda: {
        "WITH": 0,
        "SELECT": 0,
        "FROM": 2,
        "INNER JOIN": 2,
        "LEFT JOIN": 2,
        "RIGHT JOIN": 2,
        "FULL JOIN": 2,
        "JOIN": 2,
        "WHERE": 2,
        "GROUP BY": 2,
        "HAVING": 2,
        "ORDER BY": 2,
        "ON": 7,
        "AND": 7,
        "OR": 7,
        "UNION": 2,
        "UNION ALL": 2,
    })

    select_item_column: int = 13
    where_condition_column: int = 13

    cte_name_column: int = 2
    cte_as_column: int = 13
    union_column: int = 2

    case_keyword_indent: int = 0      # relative within select item column
    case_branch_indent: int = 2       # WHEN/THEN/ELSE indentation relative to CASE line
    case_then_align: int = 10         # align THEN expr start relative to CASE line (approx)


class SqlTokenizer:
    """
    A simple SQL tokenizer (standard library only).
    - Ignores whitespace
    - Treats single-quoted literals as STRING (handles doubled quotes: '')
    - Does not rely solely on regex
    """

    def tokenize(self, sql: str) -> List[Token]:
        tokens: List[Token] = []
        i = 0
        n = len(sql)

        while i < n:
            ch = sql[i]

            if ch.isspace():
                i += 1
                continue

            if ch == "'":
                start = i
                i += 1
                while i < n:
                    if sql[i] == "'":
                        if i + 1 < n and sql[i + 1] == "'":
                            i += 2
                            continue
                        i += 1
                        break
                    i += 1
                tokens.append(Token(TokenKind.STRING, sql[start:i]))
                continue

            if ch.isalpha() or ch == "_":
                start = i
                i += 1
                while i < n and (sql[i].isalnum() or sql[i] in ("_", "$")):
                    i += 1
                tokens.append(Token(TokenKind.WORD, sql[start:i]))
                continue

            if ch.isdigit():
                start = i
                i += 1
                while i < n and (sql[i].isdigit() or sql[i] == "."):
                    i += 1
                tokens.append(Token(TokenKind.NUMBER, sql[start:i]))
                continue

            two = sql[i:i + 2]
            if two in ("<>", "<=", ">=", "!=", "||"):
                tokens.append(Token(TokenKind.OPERATOR, two))
                i += 2
                continue

            if ch in "=+-*/<>":
                tokens.append(Token(TokenKind.OPERATOR, ch))
                i += 1
                continue

            if ch in "(),;.":
                tokens.append(Token(TokenKind.SYMBOL, ch))
                i += 1
                continue

            tokens.append(Token(TokenKind.SYMBOL, ch))
            i += 1

        return tokens


class SqlFormatter:
    """
    SQL formatter supporting:
    - Parentheses nesting with stack-based indentation
    - Recursive formatting for subqueries in parentheses
    - CTE (WITH ... AS (...))
    - UNION / UNION ALL (top-level)
    - Enhanced SELECT expression formatting (CASE WHEN THEN ELSE END)
    - Expanded operator spacing rules (IN / NOT IN / LIKE / BETWEEN / IS NULL / etc.)
    """

    _BASE_CLAUSES = (
        "WITH",
        "SELECT",
        "FROM",
        "INNER JOIN",
        "LEFT JOIN",
        "RIGHT JOIN",
        "FULL JOIN",
        "JOIN",
        "ON",
        "WHERE",
        "AND",
        "OR",
        "GROUP BY",
        "HAVING",
        "ORDER BY",
    )

    _UNION_CLAUSES = ("UNION", "UNION ALL")

    # operator-like words (rendered with operator spacing rules)
    _OP_WORDS = {
        "IN", "LIKE", "BETWEEN", "IS", "NOT", "NULL", "EXISTS",
        "TRUE", "FALSE",
    }

    # multiword operators we merge for rendering/spacing
    _MULTIWORD_OPERATORS = (
        ("NOT", "IN"),
        ("NOT", "LIKE"),
        ("IS", "NULL"),
        ("IS", "NOT"),
        ("IS", "NOT", "NULL"),
        ("UNION", "ALL"),
    )

    def __init__(self, config: LayoutConfig):
        self.config = config

    def format_sql(self, sql: str) -> str:
        """Public API: format 1-line SQL into formatted SQL string."""
        tokens = SqlTokenizer().tokenize(sql)
        return self._format_any(tokens, indent_stack=[0]).rstrip()

def _merge_multiword_keywords(self, tokens):
    out = []
    i = 0
    while i < len(tokens):
        t = tokens[i]
        if t.kind.name == "WORD":
            w = t.text.upper()

            if w in ("GROUP", "ORDER") and i + 1 < len(tokens):
                t2 = tokens[i + 1]
                if t2.kind.name == "WORD" and t2.text.upper() == "BY":
                    out.append(type(t)(t.kind, f"{w} BY"))
                    i += 2
                    continue

            if w in ("INNER", "LEFT", "RIGHT", "FULL") and i + 1 < len(tokens):
                t2 = tokens[i + 1]
                if t2.kind.name == "WORD" and t2.text.upper() == "JOIN":
                    out.append(type(t)(t.kind, f"{w} JOIN"))
                    i += 2
                    continue

            if w == "UNION" and i + 1 < len(tokens):
                t2 = tokens[i + 1]
                if t2.kind.name == "WORD" and t2.text.upper() == "ALL":
                    out.append(type(t)(t.kind, "UNION ALL"))
                    i += 2
                    continue

        out.append(t)
        i += 1
    return out


    # ---------------------------
    # Top dispatcher (CTE / UNION)
    # ---------------------------

    def _format_any(self, tokens: Sequence[Token], indent_stack: List[int]) -> str:
        """
        Format a statement that may contain:
        - WITH (CTE)
        - UNION / UNION ALL
        - or just a single query block
        """
        tokens = self._merge_multiword_keywords(list(tokens))
        tokens = self._merge_multiword_operators(tokens)

        # Handle trailing semicolon at statement level
        has_semicolon = bool(tokens) and tokens[-1].kind == TokenKind.SYMBOL and tokens[-1].text == ";"
        if has_semicolon:
            tokens = tokens[:-1]

        # CTE if starts with WITH at depth 0
        if self._starts_with_with(tokens):
            formatted = self._format_with_cte(tokens, indent_stack)
        else:
            formatted = self._format_union_or_single(tokens, indent_stack)

        if has_semicolon:
            formatted = formatted.rstrip() + ";"
        return formatted

    def _format_union_or_single(self, tokens: Sequence[Token], indent_stack: List[int]) -> str:
        """
        Split top-level UNION / UNION ALL at depth 0 and format each segment as a query block.
        """
        segments, unions = self._split_by_union_at_depth0(tokens)
        if len(segments) == 1:
            return self._format_query_block(segments[0], indent_stack)

        lines: List[str] = []
        for idx, seg in enumerate(segments):
            if idx > 0:
                union_kw = unions[idx - 1]
                base = indent_stack[-1]
                union_col = base + self.config.union_column
                lines.append(" " * union_col + union_kw)
            lines.append(self._format_query_block(seg, indent_stack))

        return "\n".join(lines)

    def _format_with_cte(self, tokens: Sequence[Token], indent_stack: List[int]) -> str:
        """
        Format WITH ... CTE list, then the main query (which may include UNION).
        Very lightweight parser:
        WITH cte_name [ (col,...) ] AS ( <subquery> ) [, cte2 ...] <main query>
        """
        base = indent_stack[-1]
        with_col = base + self._col("WITH")
        cte_name_col = base + self.config.cte_name_column
        cte_as_col = base + self.config.cte_as_column

        # consume WITH
        i = 0
        if not (tokens and tokens[0].kind == TokenKind.WORD and tokens[0].text.upper() == "WITH"):
            return self._format_union_or_single(tokens, indent_stack)
        i += 1

        cte_lines: List[str] = []
        first_cte = True

        while i < len(tokens):
            # Stop when we hit SELECT of main query at depth0
            if self._is_word(tokens[i], "SELECT"):
                break

            # Parse CTE name
            name_tok = tokens[i]
            if name_tok.kind != TokenKind.WORD:
                # fallback: treat remaining as main query
                break
            cte_name = name_tok.text
            i += 1

            # Optional column list: (a,b,c)
            col_list_tokens: List[Token] = []
            if i < len(tokens) and tokens[i].kind == TokenKind.SYMBOL and tokens[i].text == "(":
                j = self._find_matching_paren(tokens, i)
                if j is None:
                    break
                col_list_tokens = list(tokens[i:j + 1])
                i = j + 1

            # Expect AS
            if not (i < len(tokens) and self._is_word(tokens[i], "AS")):
                break
            i += 1

            # Expect ( subquery )
            if not (i < len(tokens) and tokens[i].kind == TokenKind.SYMBOL and tokens[i].text == "("):
                break
            j = self._find_matching_paren(tokens, i)
            if j is None:
                break
            inner = list(tokens[i + 1:j])  # subquery tokens
            i = j + 1

            # Optional comma between CTEs
            has_comma = (i < len(tokens) and tokens[i].kind == TokenKind.SYMBOL and tokens[i].text == ",")
            if has_comma:
                i += 1

            # Render header line
            prefix = " " * (with_col if first_cte else cte_name_col)
            head_kw = "WITH " if first_cte else ""
            first_cte = False

            name_part = cte_name
            if col_list_tokens:
                name_part += self._normalize_spacing("".join(self._render_token_stream(col_list_tokens)))

            # align AS if desired
            head = prefix + head_kw + name_part
            if len(head) < cte_as_col:
                head += " " * (cte_as_col - len(head))
            head += " AS ("

            # format inner query recursively (it can contain UNION too)
            indent_stack.append(indent_stack[-1] + self.config.indent_width)
            formatted_inner = self._format_any(inner, indent_stack)
            indent_stack.pop()

            close_line = " " * (cte_as_col) + ")"
            if has_comma:
                close_line += ","

            cte_lines.append(head)
            cte_lines.append(formatted_inner)
            cte_lines.append(close_line)

        # Remaining tokens are the main query (could be UNION)
        main_tokens = list(tokens[i:]) if i < len(tokens) else []
        main_formatted = self._format_union_or_single(main_tokens, indent_stack) if main_tokens else ""

        return "\n".join([*cte_lines, main_formatted]).rstrip()

    # ---------------------------
    # Query block formatting (clauses)
    # ---------------------------

    def _format_query_block(self, tokens: Sequence[Token], indent_stack: List[int]) -> str:
        """
        Format a single query block (SELECT ...).
        Parentheses subqueries inside expressions are handled recursively when rendering.
        """
        clauses = self._split_into_clauses(tokens)
        lines: List[str] = []

        for clause_name, clause_tokens in clauses:
            if clause_name == "SELECT":
                lines.extend(self._format_select_clause(clause_tokens, indent_stack))
            elif clause_name == "WHERE":
                lines.extend(self._format_where_clause(clause_tokens, indent_stack))
            else:
                lines.extend(self._format_generic_clause(clause_name, clause_tokens, indent_stack))

        return "\n".join(lines).rstrip()

    def _split_into_clauses(self, tokens: Sequence[Token]) -> List[Tuple[str, List[Token]]]:
        """
        Split tokens into (clause_name, clause_body_tokens).
        Clause detection is only at nesting depth 0.
        """
        tokens = self._merge_multiword_keywords(list(tokens))
        tokens = self._merge_multiword_operators(tokens)

        result: List[Tuple[str, List[Token]]] = []
        i = 0
        depth = 0
        current_clause: Optional[str] = None
        current_body: List[Token] = []

        def flush():
            nonlocal current_clause, current_body
            if current_clause is not None:
                result.append((current_clause, current_body))
            current_clause = None
            current_body = []

        while i < len(tokens):
            tok = tokens[i]

            if tok.kind == TokenKind.SYMBOL and tok.text == "(":
                depth += 1
                current_body.append(tok)
                i += 1
                continue
            if tok.kind == TokenKind.SYMBOL and tok.text == ")":
                depth = max(0, depth - 1)
                current_body.append(tok)
                i += 1
                continue

            if depth == 0 and self._is_clause_token(tok):
                flush()
                current_clause = tok.text.upper()
                i += 1
                continue

            current_body.append(tok)
            i += 1

        flush()
        if not result and tokens:
            return [("GENERIC", list(tokens))]
        return result

    def _is_clause_token(self, tok: Token) -> bool:
        if tok.kind != TokenKind.WORD:
            return False
        return tok.text.upper() in self._BASE_CLAUSES

    # ---------------------------
    # SELECT / WHERE / GENERIC
    # ---------------------------

def _format_select_clause(self, body: Sequence[Token], indent_stack: List[int]) -> List[str]:
    """
    SELECT:
    - SELECT + 1 space only
    - 1 item per line
    - commas at end
    - first column does NOT align by padding SELECT
    """
    items = self._split_by_comma_at_depth0(body)

    base = indent_stack[-1]
    kw_col = base + self._col("SELECT")
    item_col = base + self.config.select_item_column

    lines: List[str] = []

    for idx, item_tokens in enumerate(items):
        is_last_item = idx == len(items) - 1
        expr = self._render_expr_with_subqueries(item_tokens, indent_stack, True)

        if idx == 0:
            # SELECT + 1 space ONLY
            line = " " * kw_col + "SELECT " + expr
        else:
            line = " " * item_col + expr

        if not is_last_item:
            line += ","

        lines.append(line)

    return lines


    def _format_where_clause(self, body: Sequence[Token], indent_stack: List[int]) -> List[str]:
        """
        WHERE:
        - WHERE at its column
        - First condition starts at where_condition_column
        - AND/OR aligned at their clause columns
        - subqueries inside conditions are recursively formatted
        """
        base = indent_stack[-1]
        where_col = base + self._col("WHERE")
        cond_col = base + self.config.where_condition_column
        and_col = base + self._col("AND")
        or_col = base + self._col("OR")

        parts = self._split_conditions_by_and_or(body)

        lines: List[str] = []
        for idx, (leader, expr_tokens) in enumerate(parts):
            expr = self._render_expr_with_subqueries(expr_tokens, indent_stack, open_paren_on_same_line=True)

            if idx == 0:
                head = " " * where_col + "WHERE "
                if len(head) < cond_col:
                    head += " " * (cond_col - len(head))
                lines.append(head + expr)
                continue

            if leader == "AND":
                lines.append(" " * and_col + "AND " + expr)
            else:
                lines.append(" " * or_col + "OR " + expr)

        return lines

    def _format_generic_clause(self, clause: str, body: Sequence[Token], indent_stack: List[int]) -> List[str]:
        """
        Generic clauses:
        - FROM / JOIN / ON / GROUP BY / HAVING / ORDER BY
        - If body contains a parenthesized subquery, format it recursively.
        """
        base = indent_stack[-1]
        kw_col = base + self._col(clause)

        rendered = self._render_expr_with_subqueries(body, indent_stack, open_paren_on_same_line=True)
        return [(" " * kw_col + clause + (" " if rendered else "") + rendered).rstrip()]

    # ---------------------------
    # CASE formatting (SELECT item)
    # ---------------------------

    def _render_select_item_lines(self, tokens: Sequence[Token], indent_stack: List[int], item_col: int) -> List[str]:
        """
        Render a SELECT item into lines:
        - If it contains CASE ... END at depth 0 => multiline formatting.
        - Otherwise => single-line expression.
        Also supports subqueries in item expressions.
        """
        tokens = self._trim_tokens(tokens)
        if not tokens:
            return []

        if self._contains_case_at_depth0(tokens):
            return self._format_case_expression(tokens, indent_stack, item_col)

        expr = self._render_expr_with_subqueries(tokens, indent_stack, open_paren_on_same_line=True)
        return [" " * item_col + expr]

    def _contains_case_at_depth0(self, tokens: Sequence[Token]) -> bool:
        depth = 0
        for t in tokens:
            if t.kind == TokenKind.SYMBOL and t.text == "(":
                depth += 1
            elif t.kind == TokenKind.SYMBOL and t.text == ")":
                depth = max(0, depth - 1)
            elif depth == 0 and t.kind == TokenKind.WORD and t.text.upper() == "CASE":
                return True
        return False

    def _format_case_expression(self, tokens: Sequence[Token], indent_stack: List[int], item_col: int) -> List[str]:
        """
        Simple CASE formatter:
        CASE
          WHEN <cond> THEN <expr>
          WHEN ...
          ELSE <expr>
        END [AS alias]

        Notes:
        - This is a maintainable, heuristic formatter (not a full SQL AST).
        - It respects parentheses nesting at depth0 for WHEN/THEN/ELSE/END detection.
        """
        base_indent = " " * item_col
        case_line_indent = " " * (item_col + self.config.case_keyword_indent)
        branch_indent = " " * (item_col + self.config.case_keyword_indent + self.config.case_branch_indent)

        # Split into: prefix(before CASE), case_body(from CASE to END), suffix(after END)
        prefix, case_body, suffix = self._split_case_segments(tokens)

        lines: List[str] = []

        # Prefix (e.g. function wrapper) -> keep on first line if exists
        if prefix:
            p = self._render_expr_with_subqueries(prefix, indent_stack, open_paren_on_same_line=True)
            lines.append(base_indent + p)

        # CASE body
        parts = self._split_case_branches(case_body)
        # parts include leading "CASE" and trailing "END ..." as tokens in branches
        # Emit "CASE" line
        lines.append(case_line_indent + "CASE")

        for kind, seg in parts:
            if kind == "WHEN":
                cond, then_expr = self._split_when_then(seg)
                cond_s = self._render_expr_with_subqueries(cond, indent_stack, True)
                then_s = self._render_expr_with_subqueries(then_expr, indent_stack, True)
                # Align THEN approximately
                pad = max(1, self.config.case_then_align - len("WHEN " + cond_s))
                lines.append(branch_indent + "WHEN " + cond_s + (" " * pad) + "THEN " + then_s)
            elif kind == "ELSE":
                else_s = self._render_expr_with_subqueries(seg, indent_stack, True)
                lines.append(branch_indent + "ELSE " + else_s)
            else:
                # unknown: fallback
                raw = self._render_expr_with_subqueries(seg, indent_stack, True)
                lines.append(branch_indent + raw)

        # END line (and possible suffix like "AS alias")
        end_line = case_line_indent + "END"
        if suffix:
            s = self._render_expr_with_subqueries(suffix, indent_stack, True)
            end_line += " " + s
        lines.append(end_line)

        # If prefix existed, ensure CASE block is still aligned under item_col:
        # (already handled via item_col-based indents)
        return lines

    def _split_case_segments(self, tokens: Sequence[Token]) -> Tuple[List[Token], List[Token], List[Token]]:
        """Split tokens into (prefix, case_body, suffix_after_end)."""
        depth = 0
        case_start = None
        end_index = None

        for i, t in enumerate(tokens):
            if t.kind == TokenKind.SYMBOL and t.text == "(":
                depth += 1
            elif t.kind == TokenKind.SYMBOL and t.text == ")":
                depth = max(0, depth - 1)
            elif depth == 0 and t.kind == TokenKind.WORD and t.text.upper() == "CASE":
                case_start = i
                break

        if case_start is None:
            return (list(tokens), [], [])

        # find matching END at depth0 after CASE
        depth = 0
        for i in range(case_start, len(tokens)):
            t = tokens[i]
            if t.kind == TokenKind.SYMBOL and t.text == "(":
                depth += 1
            elif t.kind == TokenKind.SYMBOL and t.text == ")":
                depth = max(0, depth - 1)
            elif depth == 0 and t.kind == TokenKind.WORD and t.text.upper() == "END":
                end_index = i
                break

        if end_index is None:
            return (list(tokens[:case_start]), list(tokens[case_start:]), [])

        prefix = list(tokens[:case_start])
        case_body = list(tokens[case_start:end_index + 1])  # include END
        suffix = list(tokens[end_index + 1:])
        return prefix, case_body, suffix

    def _split_case_branches(self, case_body: Sequence[Token]) -> List[Tuple[str, List[Token]]]:
        """
        Given tokens starting with CASE and ending with END,
        return list of branches: ("WHEN", tokens_between_WHEN_and_next), ("ELSE", ...).
        """
        tokens = list(case_body)
        if not tokens:
            return []

        # remove leading CASE and trailing END for branch parsing
        if self._is_word(tokens[0], "CASE"):
            tokens = tokens[1:]
        if tokens and self._is_word(tokens[-1], "END"):
            tokens = tokens[:-1]

        branches: List[Tuple[str, List[Token]]] = []
        depth = 0
        cur_kind = ""
        cur: List[Token] = []

        def flush():
            nonlocal cur_kind, cur
            if cur_kind and cur:
                branches.append((cur_kind, self._trim_tokens(cur)))
            cur_kind = ""
            cur = []

        i = 0
        while i < len(tokens):
            t = tokens[i]
            if t.kind == TokenKind.SYMBOL and t.text == "(":
                depth += 1
                cur.append(t)
                i += 1
                continue
            if t.kind == TokenKind.SYMBOL and t.text == ")":
                depth = max(0, depth - 1)
                cur.append(t)
                i += 1
                continue

            if depth == 0 and t.kind == TokenKind.WORD:
                w = t.text.upper()
                if w == "WHEN":
                    flush()
                    cur_kind = "WHEN"
                    i += 1
                    continue
                if w == "ELSE":
                    flush()
                    cur_kind = "ELSE"
                    i += 1
                    continue

            cur.append(t)
            i += 1

        flush()
        return branches

    def _split_when_then(self, when_branch_tokens: Sequence[Token]) -> Tuple[List[Token], List[Token]]:
        """
        Split WHEN branch tokens into (condition_tokens, then_expr_tokens) around THEN at depth0.
        """
        depth = 0
        cond: List[Token] = []
        then_expr: List[Token] = []
        seen_then = False

        for t in when_branch_tokens:
            if t.kind == TokenKind.SYMBOL and t.text == "(":
                depth += 1
            elif t.kind == TokenKind.SYMBOL and t.text == ")":
                depth = max(0, depth - 1)

            if depth == 0 and t.kind == TokenKind.WORD and t.text.upper() == "THEN" and not seen_then:
                seen_then = True
                continue

            if not seen_then:
                cond.append(t)
            else:
                then_expr.append(t)

        return self._trim_tokens(cond), self._trim_tokens(then_expr)

    # ---------------------------
    # Subquery handling (recursive)
    # ---------------------------

    def _render_expr_with_subqueries(
        self,
        tokens: Sequence[Token],
        indent_stack: List[int],
        open_paren_on_same_line: bool,
    ) -> str:
        """
        Render an expression, but when encountering "( ... )" that looks like a SQL subquery,
        format it recursively with indentation stack push/pop.
        """
        out_parts: List[str] = []
        i = 0

        while i < len(tokens):
            tok = tokens[i]

            if tok.kind == TokenKind.SYMBOL and tok.text == "(":
                j = self._find_matching_paren(tokens, i)
                if j is None:
                    out_parts.append("(")
                    i += 1
                    continue

                inner = list(tokens[i + 1:j])

                if self._looks_like_subquery(inner):
                    opening = "("
                    if open_paren_on_same_line:
                        out_parts.append(opening)
                    else:
                        out_parts.append("\n" + " " * indent_stack[-1] + opening)

                    indent_stack.append(indent_stack[-1] + self.config.indent_width)
                    formatted_inner = self._format_any(inner, indent_stack)
                    indent_stack.pop()

                    close_line = "\n" + " " * indent_stack[-1] + ")"
                    out_parts.append("\n" + formatted_inner + close_line)

                    i = j + 1
                    continue

                out_parts.append(self._render_expr(tokens[i:j + 1]))
                i = j + 1
                continue

            out_parts.append(tok.text)
            i += 1

        return self._normalize_spacing(" ".join(out_parts))

    def _looks_like_subquery(self, inner_tokens: Sequence[Token]) -> bool:
        """
        Heuristic: treat as subquery if it contains SELECT or WITH at depth 0.
        """
        tokens = self._merge_multiword_keywords(list(inner_tokens))
        tokens = self._merge_multiword_operators(tokens)

        depth = 0
        for t in tokens:
            if t.kind == TokenKind.SYMBOL and t.text == "(":
                depth += 1
            elif t.kind == TokenKind.SYMBOL and t.text == ")":
                depth = max(0, depth - 1)
            elif depth == 0 and t.kind == TokenKind.WORD and t.text.upper() in ("SELECT", "WITH"):
                return True
        return False

    def _find_matching_paren(self, tokens: Sequence[Token], open_index: int) -> Optional[int]:
        """Find matching ')' index for '(' at open_index."""
        depth = 0
        for i in range(open_index, len(tokens)):
            t = tokens[i]
            if t.kind == TokenKind.SYMBOL and t.text == "(":
                depth += 1
            elif t.kind == TokenKind.SYMBOL and t.text == ")":
                depth -= 1
                if depth == 0:
                    return i
        return None

    # ---------------------------
    # UNION / CTE split helpers
    # ---------------------------

    def _split_by_union_at_depth0(self, tokens: Sequence[Token]) -> Tuple[List[List[Token]], List[str]]:
        """
        Split tokens by UNION / UNION ALL at depth 0.
        Returns (segments, union_keywords_between_segments)
        """
        segs: List[List[Token]] = []
        unions: List[str] = []

        cur: List[Token] = []
        depth = 0
        i = 0

        while i < len(tokens):
            t = tokens[i]

            if t.kind == TokenKind.SYMBOL and t.text == "(":
                depth += 1
                cur.append(t)
                i += 1
                continue
            if t.kind == TokenKind.SYMBOL and t.text == ")":
                depth = max(0, depth - 1)
                cur.append(t)
                i += 1
                continue

            if depth == 0 and t.kind == TokenKind.WORD and t.text.upper() == "UNION":
                # check UNION ALL
                if i + 1 < len(tokens) and tokens[i + 1].kind == TokenKind.WORD and tokens[i + 1].text.upper() == "ALL":
                    segs.append(self._trim_tokens(cur))
                    unions.append("UNION ALL")
                    cur = []
                    i += 2
                    continue
                segs.append(self._trim_tokens(cur))
                unions.append("UNION")
                cur = []
                i += 1
                continue

            cur.append(t)
            i += 1

        segs.append(self._trim_tokens(cur))
        segs = [s for s in segs if s]
        return segs, unions

    def _starts_with_with(self, tokens: Sequence[Token]) -> bool:
        return bool(tokens) and tokens[0].kind == TokenKind.WORD and tokens[0].text.upper() == "WITH"

    # ---------------------------
    # Token splitting helpers
    # ---------------------------

    def _split_by_comma_at_depth0(self, tokens: Sequence[Token]) -> List[List[Token]]:
        parts: List[List[Token]] = []
        cur: List[Token] = []
        depth = 0

        for t in tokens:
            if t.kind == TokenKind.SYMBOL and t.text == "(":
                depth += 1
                cur.append(t)
                continue
            if t.kind == TokenKind.SYMBOL and t.text == ")":
                depth = max(0, depth - 1)
                cur.append(t)
                continue

            if depth == 0 and t.kind == TokenKind.SYMBOL and t.text == ",":
                parts.append(cur)
                cur = []
                continue

            cur.append(t)

        if cur or not parts:
            parts.append(cur)

        return [p for p in (self._trim_tokens(p) for p in parts) if p]

    def _split_conditions_by_and_or(self, tokens: Sequence[Token]) -> List[Tuple[str, List[Token]]]:
        """
        Split WHERE body into:
        - first: ("", expr)
        - next: ("AND"/"OR", expr)
        Only at depth 0.
        """
        tokens = self._merge_multiword_keywords(list(tokens))
        tokens = self._merge_multiword_operators(tokens)

        depth = 0
        parts: List[Tuple[str, List[Token]]] = []
        cur: List[Token] = []
        leader = ""

        def flush():
            nonlocal leader, cur
            expr = self._trim_tokens(cur)
            if expr:
                parts.append((leader, expr))
            leader = ""
            cur = []

        for t in tokens:
            if t.kind == TokenKind.SYMBOL and t.text == "(":
                depth += 1
                cur.append(t)
                continue
            if t.kind == TokenKind.SYMBOL and t.text == ")":
                depth = max(0, depth - 1)
                cur.append(t)
                continue

            if depth == 0 and t.kind == TokenKind.WORD and t.text.upper() in ("AND", "OR"):
                flush()
                leader = t.text.upper()
                continue

            cur.append(t)

        flush()
        if not parts and tokens:
            return [("", self._trim_tokens(list(tokens)))]
        return parts

    def _trim_tokens(self, tokens: Sequence[Token]) -> List[Token]:
        return [t for t in tokens if not (t.kind == TokenKind.SYMBOL and t.text == ";")]

    # ---------------------------
    # Keyword/operator merging
    # ---------------------------

    def _merge_multiword_keywords(self, tokens: List[Token]) -> List[Token]:
        """
        Merge multi-word clauses:
        - GROUP BY / ORDER BY
        - (INNER|LEFT|RIGHT|FULL) JOIN
        - UNION ALL (as a clause keyword)
        """
        out: List[Token] = []
        i = 0
        while i < len(tokens):
            t = tokens[i]
            if t.kind == TokenKind.WORD:
                w = t.text.upper()

                if w in ("GROUP", "ORDER") and i + 1 < len(tokens):
                    t2 = tokens[i + 1]
                    if t2.kind == TokenKind.WORD and t2.text.upper() == "BY":
                        out.append(Token(TokenKind.WORD, f"{w} BY"))
                        i += 2
                        continue

                if w in ("INNER", "LEFT", "RIGHT", "FULL") and i + 1 < len(tokens):
                    t2 = tokens[i + 1]
                    if t2.kind == TokenKind.WORD and t2.text.upper() == "JOIN":
                        out.append(Token(TokenKind.WORD, f"{w} JOIN"))
                        i += 2
                        continue

                if w == "UNION" and i + 1 < len(tokens):
                    t2 = tokens[i + 1]
                    if t2.kind == TokenKind.WORD and t2.text.upper() == "ALL":
                        out.append(Token(TokenKind.WORD, "UNION ALL"))
                        i += 2
                        continue

            out.append(t)
            i += 1
        return out

    def _merge_multiword_operators(self, tokens: List[Token]) -> List[Token]:
        """
        Merge multiword operators for spacing/rendering, e.g.:
        - NOT IN / NOT LIKE
        - IS NULL / IS NOT / IS NOT NULL
        """
        out: List[Token] = []
        i = 0
        n = len(tokens)

        def match(seq: Tuple[str, ...]) -> bool:
            if i + len(seq) > n:
                return False
            for k, word in enumerate(seq):
                tk = tokens[i + k]
                if tk.kind != TokenKind.WORD or tk.text.upper() != word:
                    return False
            return True

        while i < n:
            merged = False
            for seq in self._MULTIWORD_OPERATORS:
                if match(seq):
                    out.append(Token(TokenKind.WORD, " ".join(seq)))
                    i += len(seq)
                    merged = True
                    break
            if merged:
                continue

            out.append(tokens[i])
            i += 1

        return out

    # ---------------------------
    # Rendering helpers (spacing)
    # ---------------------------

    def _render_expr(self, tokens: Sequence[Token]) -> str:
        """Render tokens to a single-line expression (spacing normalized)."""
        raw = "".join(self._render_token_stream(tokens))
        return self._normalize_spacing(raw)

def _render_token_stream(self, tokens: Sequence[Token]) -> Iterable[str]:
    """
    Improved spacing rules:
    - '.' NEVER has spaces around it
    - No space before ',', ';', ')'
    - No space after '('
    - Operators have spaces around
    """
    prev: Optional[Token] = None

    def is_oplike(t: Token) -> bool:
        if t.kind == TokenKind.OPERATOR:
            return True
        if t.kind == TokenKind.WORD and t.text.upper() in self._OP_WORDS:
            return True
        if t.kind == TokenKind.WORD and any(
            t.text.upper() == " ".join(seq) for seq in self._MULTIWORD_OPERATORS
        ):
            return True
        return False

    for t in tokens:
        if prev is None:
            yield t.text
            prev = t
            continue

        # ===== DOT STRICT RULE (最優先) =====
        if t.kind == TokenKind.SYMBOL and t.text == ".":
            yield t.text
            prev = t
            continue

        if prev.kind == TokenKind.SYMBOL and prev.text == ".":
            yield t.text
            prev = t
            continue
        # ====================================

        # tight punctuation
        if t.kind == TokenKind.SYMBOL and t.text in (",", ";", ")"):
            yield t.text
            prev = t
            continue

        if prev.kind == TokenKind.SYMBOL and prev.text == "(":
            yield t.text
            prev = t
            continue

        # operator spacing
        if is_oplike(t) or is_oplike(prev):
            yield " " + t.text
            prev = t
            continue

        yield " " + t.text
        prev = t

    def _normalize_spacing(self, s: str) -> str:
        """Normalize repeated spaces using a simple scan (no regex dependency)."""
        out: List[str] = []
        prev_space = False
        for ch in s.strip():
            if ch.isspace():
                if not prev_space:
                    out.append(" ")
                prev_space = True
            else:
                out.append(ch)
                prev_space = False
        return "".join(out)

    def _col(self, clause: str) -> int:
        """Get start column for a clause (configured)."""
        return self.config.clause_columns.get(clause, 0)

    def _is_word(self, t: Token, word: str) -> bool:
        return t.kind == TokenKind.WORD and t.text.upper() == word.upper()


def format_sql(sql: str, config: Optional[LayoutConfig] = None) -> str:
    """Convenience function."""
    cfg = config or LayoutConfig()
    return SqlFormatter(cfg).format_sql(sql)


if __name__ == "__main__":
    examples = [
        # original sample
        "maintxt",
    ]

    for before in examples:
        print("---- BEFORE ----")
        print(before)
        print("\n---- AFTER ----")
        print(format_sql(before))
        print()