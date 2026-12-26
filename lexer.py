# ============================================================
#  Cryo Compiler - Lexer  (v0.2)
# ============================================================

import os
from enum import Enum, auto
from dataclasses import dataclass
from typing import Optional, List


class TokenType(Enum):
    # Keywords
    FN       = auto()
    RETURN   = auto()
    IMPORT   = auto()
    LIBRARY  = auto()
    IF       = auto()
    ELSE     = auto()
    FOR      = auto()
    WHILE    = auto()
    NULL     = auto()
    STRUCT   = auto()
    ENUM     = auto()
    CONST    = auto()
    NEW      = auto()
    TRY      = auto()
    CATCH    = auto()
    FINALLY  = auto()
    DEFER    = auto()
    BREAK    = auto()
    CONTINUE = auto()
    SWITCH   = auto()
    CASE     = auto()
    DEFAULT  = auto()
    ASSERT   = auto()
    SAFE     = auto()
    UNSAFE   = auto()
    DO       = auto()
    IN       = auto()
    MAP      = auto()
    AS       = auto()
    SKILL    = auto()
    PERMISSIONS = auto()   # 11.12: declared capability requirements
    SPAWN    = auto()
    AWAIT    = auto()
    FUTURE   = auto()
    SCHEMA   = auto()
    TOOL     = auto()
    MATCH    = auto()
    TRAIT    = auto()
    IMPL     = auto()
    PUB      = auto()
    # Types
    TYPE_INT    = auto()
    TYPE_NUMBER = auto()
    TYPE_STRING = auto()
    TYPE_BOOL   = auto()
    TYPE_VOID   = auto()
    # Literals
    INT_LIT   = auto()
    FLOAT_LIT = auto()
    STR_LIT   = auto()
    BOOL_LIT  = auto()
    # Identifier
    IDENT = auto()
    # Arithmetic
    PLUS    = auto()
    MINUS   = auto()
    STAR    = auto()
    SLASH   = auto()
    PERCENT = auto()
    # Assignment
    ASSIGN       = auto()
    BODY_ASSIGN  = auto()
    PLUS_ASSIGN  = auto()
    MINUS_ASSIGN = auto()
    STAR_ASSIGN  = auto()
    SLASH_ASSIGN = auto()
    PERCENT_ASSIGN = auto()
    AMP_ASSIGN     = auto()
    PIPE_ASSIGN    = auto()
    CARET_ASSIGN   = auto()
    SHL_ASSIGN     = auto()
    SHR_ASSIGN     = auto()
    PLUS_PLUS    = auto()
    MINUS_MINUS  = auto()
    # Comparison
    EQ  = auto()
    NEQ = auto()
    LT  = auto()
    GT  = auto()
    LEQ = auto()
    GEQ = auto()
    # Logical
    AND = auto()
    OR  = auto()
    NOT = auto()
    # Bitwise
    AMP   = auto()   # &
    PIPE  = auto()   # |
    PIPE_GT = auto() # |> (pipe operator)
    CARET = auto()   # ^
    TILDE = auto()   # ~
    SHL   = auto()   # <<
    SHR   = auto()   # >>
    # Special
    ARROW     = auto()
    FAT_ARROW = auto()   # => (lambda)
    NULL_COAL = auto()
    NULL_COAL_ASSIGN = auto()
    QUESTION_DOT = auto()
    QUESTION  = auto()
    # Punctuation
    LPAREN    = auto()
    RPAREN    = auto()
    LBRACE    = auto()
    RBRACE    = auto()
    LBRACKET  = auto()
    RBRACKET  = auto()
    SEMICOLON = auto()
    COMMA     = auto()
    COLON     = auto()
    COLON_COLON = auto()
    DOT       = auto()
    RANGE      = auto()   # ..   (exclusive range, e.g. for i in 0..n)
    RANGE_INCL = auto()   # ..=  (inclusive range, e.g. for i in 1..=n)
    # Foreign language
    LANG_TAG   = auto()
    LANG_BLOCK = auto()
    # EOF
    EOF = auto()


KEYWORDS = {
    'fn':      TokenType.FN,
    'return':  TokenType.RETURN,
    'import':  TokenType.IMPORT,
    'library': TokenType.LIBRARY,
    'if':      TokenType.IF,
    'else':    TokenType.ELSE,
    'for':     TokenType.FOR,
    'while':   TokenType.WHILE,
    'null':    TokenType.NULL,
    'struct':  TokenType.STRUCT,
    'enum':    TokenType.ENUM,
    'const':   TokenType.CONST,
    'new':     TokenType.NEW,
    'try':     TokenType.TRY,
    'catch':   TokenType.CATCH,
    'finally': TokenType.FINALLY,
    'defer':   TokenType.DEFER,
    'break':    TokenType.BREAK,
    'continue': TokenType.CONTINUE,
    'switch':   TokenType.SWITCH,
    'case':     TokenType.CASE,
    'default':  TokenType.DEFAULT,
    'assert':   TokenType.ASSERT,
    'safe':     TokenType.SAFE,
    'unsafe':   TokenType.UNSAFE,
    'do':       TokenType.DO,
    'in':       TokenType.IN,
    'map':      TokenType.MAP,
    'as':       TokenType.AS,
    'skill':    TokenType.SKILL,
    'permissions': TokenType.PERMISSIONS,
    'spawn':    TokenType.SPAWN,
    'await':    TokenType.AWAIT,
    'future':   TokenType.FUTURE,
    'schema':   TokenType.SCHEMA,
    'tool':     TokenType.TOOL,
    'match':    TokenType.MATCH,
    'trait':    TokenType.TRAIT,
    'impl':     TokenType.IMPL,
    'pub':      TokenType.PUB,
    'int':     TokenType.TYPE_INT,
    'number':  TokenType.TYPE_NUMBER,
    'string':  TokenType.TYPE_STRING,
    'bool':    TokenType.TYPE_BOOL,
    'void':    TokenType.TYPE_VOID,
    'true':    TokenType.BOOL_LIT,
    'false':   TokenType.BOOL_LIT,
}

TYPE_TOKENS = (
    TokenType.TYPE_INT, TokenType.TYPE_NUMBER,
    TokenType.TYPE_STRING, TokenType.TYPE_BOOL,
    TokenType.TYPE_VOID,
)


@dataclass
class Token:
    type:  TokenType
    value: str
    line:  int
    col:   int

    def __repr__(self):
        return f"Token({self.type.name}, {self.value!r}, {self.line}:{self.col})"


# 11.39 — what a `\$` escape leaves behind, so the parser can tell a literal
# `${…}` from a live interpolation.
#
# It STANDS IN FOR the '$' rather than sitting in front of it. Keeping the '$'
# and marking it would not work: `${` still matches, so the interpolation fires
# anyway — which is the first way I got this wrong.
#
# NUL rather than a backslash, which is the second way: `\\${x}` is an escaped
# backslash followed by a REAL interpolation, and it unescapes to a backslash
# then `${` — byte-identical to what a backslash-marked `\${x}` would leave.
# The two become indistinguishable and one silently takes the other's meaning.
# NUL cannot occur in Cryo source, so it cannot collide with anything.
ESC_DOLLAR = '\x00'


class LexerError(Exception):
    pass


class Lexer:
    def __init__(self, source):
        # Ignores UTF-8 BOM at the beginning (common in Windows editors/PowerShell)
        if source.startswith('﻿'):
            source = source[1:]
        self.source = source
        self.pos    = 0
        self.line   = 1
        self.col    = 1

    def _error(self, msg):
        raise LexerError(f"[Syntax Error] Line {self.line}, Col {self.col}: {msg}")

    def _peek(self, offset=0):
        idx = self.pos + offset
        return self.source[idx] if idx < len(self.source) else None

    def _advance(self):
        ch = self.source[self.pos]
        self.pos += 1
        if ch == '\n':
            self.line += 1
            self.col = 1
        else:
            self.col += 1
        return ch

    def _skip(self):
        while self.pos < len(self.source):
            ch = self._peek()
            if ch in ' \t\r\n':
                self._advance()
            elif ch == '/' and self._peek(1) == '/':
                while self.pos < len(self.source) and self._peek() != '\n':
                    self._advance()
            elif ch == '/' and self._peek(1) == '*':
                self._advance(); self._advance()
                while self.pos < len(self.source):
                    if self._peek() == '*' and self._peek(1) == '/':
                        self._advance(); self._advance(); break
                    self._advance()
            else:
                break

    def _read_ident(self):
        start = self.pos
        while self.pos < len(self.source) and (self.source[self.pos].isalnum() or self.source[self.pos] == '_'):
            self._advance()
        return self.source[start:self.pos]

    def _read_number(self, sl, sc):
        # Prefixes: 0x (hex), 0b (binary), 0o (octal). Underscores allowed.
        if self._peek() == '0' and self._peek(1) in ('x', 'X', 'b', 'B', 'o', 'O'):
            self._advance()                      # '0'
            base_ch = self._advance().lower()    # 'x' / 'b' / 'o'
            base = {'x': 16, 'b': 2, 'o': 8}[base_ch]
            digits = '0123456789abcdef'[:base]
            raw = ''
            while self.pos < len(self.source):
                c = self._peek()
                if c == '_':
                    self._advance(); continue
                if c is not None and c.lower() in digits:
                    raw += self._advance()
                else:
                    break
            if not raw:
                self._error(f"Invalid numeric literal after '0{base_ch}'")
            return Token(TokenType.INT_LIT, str(int(raw, base)), sl, sc)

        num = ''; is_float = False
        while self.pos < len(self.source):
            c = self._peek()
            if c == '_':
                self._advance(); continue
            # a '.' is a decimal point only if it is not the start of a '..'
            # range token — otherwise '0..n' would swallow the first dot as '0.'
            if c.isdigit() or (c == '.' and not is_float and self._peek(1) != '.'):
                if c == '.':
                    is_float = True
                num += self._advance()
            else:
                break
        # Exponent: 1e10, 1.5e3, 2E-4. Only when a digit follows the `e` (after
        # an optional sign), so `2e` stays `2` followed by the identifier `e`.
        # The `e` is lower-cased so the token text does not depend on spelling;
        # selfhost/lexer.cryo applies the same rule, keeping the streams equal.
        if self._peek() in ('e', 'E'):
            k = 1
            if self._peek(k) in ('+', '-'):
                k += 1
            nxt = self._peek(k)
            if nxt is not None and nxt.isdigit():
                self._advance()
                num += 'e'
                if k == 2:
                    num += self._advance()
                while self._peek() is not None and self._peek().isdigit():
                    num += self._advance()
                is_float = True
        return Token(TokenType.FLOAT_LIT if is_float else TokenType.INT_LIT, num, sl, sc)

    def _read_block_string(self, sl, sc):
        """`\"\"\"` … `\"\"\"`: text over several lines, written at the indentation of
        the code around it.

        The line break after the opening quotes and the one before the closing
        quotes are not part of the text, and the indentation every line shares
        (the closing quotes' line included) is removed. Escapes and `${…}` work
        as in any other string.
        """
        start = self.pos + 3
        end = start
        while True:
            end = self.source.find('"""', end)
            if end < 0:
                self._error("Unterminated string")
            back = end
            while back > start and self.source[back - 1] == '\\':
                back -= 1
            if (end - back) % 2 == 0:
                break
            end += 1
        while self.pos < end + 3:
            self._advance()
        text = self.source[start:end].replace('\r\n', '\n')
        lines = text.split('\n')
        if len(lines) > 1:
            if not lines[0].strip():
                lines = lines[1:]
            closing = not lines[-1].strip()
            shared = [l[:len(l) - len(l.lstrip())] for i, l in enumerate(lines)
                      if l.strip() or (closing and i == len(lines) - 1)]
            cut = len(os.path.commonprefix(shared)) if shared else 0
            if closing:
                lines = lines[:-1]
            text = '\n'.join(l[cut:] for l in lines)
        inner = Lexer('')
        inner.source, inner.line, inner.col = text, sl, sc
        out = ''
        while inner.pos < len(text):
            out += inner._string_char()
        return Token(TokenType.STR_LIT, out, sl, sc)

    def _string_char(self):
        """The next character of a string's text, with an escape resolved."""
        if self._peek() == '\\':
            self._advance()
            esc = self._advance()
            # 11.39 — `\$` has to survive as an ESCAPE rather than collapse
            # to a bare '$'. The parser re-scans this value for `${…}` and
            # interpolates whatever it finds, so unescaping here left it no
            # way to tell `\${x}` from `${x}` — and there was then no way to
            # write a literal `${…}` in a Cryo string at all. Neither pass
            # was wrong on its own; the information was simply dropped
            # between them.
            #
            # The marker is NUL, not a backslash. A backslash cannot work:
            # `\\${x}` (an escaped backslash, then a REAL interpolation)
            # unescapes to a backslash followed by `${`, which is
            # byte-identical to what `\${x}` would leave — the two cases
            # become indistinguishable and one of them silently gets the
            # wrong answer. NUL cannot appear in Cryo source, so it cannot
            # collide with anything. Consumed in parser._string_literal.
            if esc == '$':
                return ESC_DOLLAR
            else:
                # `r` was missing, and the fallback below turns an unknown
                # escape into the character itself — so `"\r"` lexed as the
                # LETTER r, silently. No literal could contain a carriage
                # return, which is what every line of CRLF text ends with.
                # Found by 13.5's trim_start/trim_end tests, where
                # trim(s) and trim_start(trim_end(s)) disagreed on a string
                # whose "\r" was not one.
                #
                # `\0` is deliberately NOT here: NUL is the ESC_DOLLAR
                # marker above, and a literal one would be indistinguishable
                # from an escaped `${`.
                return {'n': '\n', 't': '\t', 'r': '\r', '\\': '\\',
                      '"': '"', "'": "'"}.get(esc, esc)
        return self._advance()

    def _read_string(self, sl, sc):
        if self.source.startswith('"""', self.pos):
            return self._read_block_string(sl, sc)
        quote = self._advance()
        s = ''
        while self.pos < len(self.source) and self._peek() != quote:
            s += self._string_char()
        if self.pos >= len(self.source):
            self._error("Unterminated string")
        self._advance()
        return Token(TokenType.STR_LIT, s, sl, sc)

    def _read_lang(self, sl, sc):
        self._advance()  # consume '>'
        lang = ''
        while self.pos < len(self.source) and self._peek() not in '<(':
            lang += self._advance()
        lang = lang.strip()
        if self._peek() == '<':
            self._advance()
            return Token(TokenType.LANG_TAG, lang, sl, sc)
        elif self._peek() == '(':
            self._advance()
            code = ''; depth = 1
            while self.pos < len(self.source) and depth > 0:
                ch = self._peek()
                if ch == '(':
                    depth += 1
                elif ch == ')':
                    depth -= 1
                    if depth == 0:
                        self._advance(); break
                code += self._advance()
            return Token(TokenType.LANG_BLOCK, lang + ':' + code, sl, sc)
        else:
            self._error(f"Expected '<' or '(' after '{lang}'")

    def tokenize(self):
        tokens = []
        while True:
            self._skip()
            if self.pos >= len(self.source):
                tokens.append(Token(TokenType.EOF, '', self.line, self.col))
                break
            sl, sc = self.line, self.col
            ch = self._peek()

            if ch == '>' and self._peek(1) and (self._peek(1).isalpha() or self._peek(1) == '_'):
                tokens.append(self._read_lang(sl, sc))
            elif ch.isalpha() or ch == '_':
                name = self._read_ident()
                tokens.append(Token(KEYWORDS.get(name, TokenType.IDENT), name, sl, sc))
            elif ch.isdigit():
                tokens.append(self._read_number(sl, sc))
            elif ch in ('"', "'"):
                tokens.append(self._read_string(sl, sc))
            elif ch == '+':
                self._advance()
                if self._peek() == '=':
                    self._advance(); tokens.append(Token(TokenType.PLUS_ASSIGN, '+=', sl, sc))
                elif self._peek() == '+':
                    self._advance(); tokens.append(Token(TokenType.PLUS_PLUS, '++', sl, sc))
                else:
                    tokens.append(Token(TokenType.PLUS, '+', sl, sc))
            elif ch == '-':
                self._advance()
                if self._peek() == '=':
                    self._advance(); tokens.append(Token(TokenType.MINUS_ASSIGN, '-=', sl, sc))
                elif self._peek() == '-':
                    self._advance(); tokens.append(Token(TokenType.MINUS_MINUS, '--', sl, sc))
                elif self._peek() == '>':
                    self._advance(); tokens.append(Token(TokenType.ARROW, '->', sl, sc))
                else:
                    tokens.append(Token(TokenType.MINUS, '-', sl, sc))
            elif ch == '*':
                self._advance()
                if self._peek() == '=':
                    self._advance(); tokens.append(Token(TokenType.STAR_ASSIGN, '*=', sl, sc))
                else:
                    tokens.append(Token(TokenType.STAR, '*', sl, sc))
            elif ch == '/':
                self._advance()
                if self._peek() == '=':
                    self._advance(); tokens.append(Token(TokenType.SLASH_ASSIGN, '/=', sl, sc))
                else:
                    tokens.append(Token(TokenType.SLASH, '/', sl, sc))
            elif ch == '%':
                self._advance()
                if self._peek() == '=':
                    self._advance(); tokens.append(Token(TokenType.PERCENT_ASSIGN, '%=', sl, sc))
                else:
                    tokens.append(Token(TokenType.PERCENT, '%', sl, sc))
            elif ch == '=':
                self._advance()
                if self._peek() == '=':
                    self._advance(); tokens.append(Token(TokenType.EQ, '==', sl, sc))
                elif self._peek() == '>':
                    self._advance(); tokens.append(Token(TokenType.FAT_ARROW, '=>', sl, sc))
                else:
                    tokens.append(Token(TokenType.ASSIGN, '=', sl, sc))
            elif ch == '!':
                self._advance()
                if self._peek() == '=':
                    self._advance(); tokens.append(Token(TokenType.NEQ, '!=', sl, sc))
                else:
                    tokens.append(Token(TokenType.NOT, '!', sl, sc))
            elif ch == '<':
                self._advance()
                if self._peek() == '=':
                    self._advance(); tokens.append(Token(TokenType.LEQ, '<=', sl, sc))
                elif self._peek() == '<':
                    self._advance()
                    if self._peek() == '=':
                        self._advance(); tokens.append(Token(TokenType.SHL_ASSIGN, '<<=', sl, sc))
                    else:
                        tokens.append(Token(TokenType.SHL, '<<', sl, sc))
                else:
                    tokens.append(Token(TokenType.LT, '<', sl, sc))
            elif ch == '>':
                self._advance()
                if self._peek() == '=':
                    self._advance(); tokens.append(Token(TokenType.GEQ, '>=', sl, sc))
                elif self._peek() == '>':
                    self._advance()
                    if self._peek() == '=':
                        self._advance(); tokens.append(Token(TokenType.SHR_ASSIGN, '>>=', sl, sc))
                    else:
                        tokens.append(Token(TokenType.SHR, '>>', sl, sc))
                else:
                    tokens.append(Token(TokenType.GT, '>', sl, sc))
            elif ch == '&':
                self._advance()
                if self._peek() == '&':
                    self._advance(); tokens.append(Token(TokenType.AND, '&&', sl, sc))
                elif self._peek() == '=':
                    self._advance(); tokens.append(Token(TokenType.AMP_ASSIGN, '&=', sl, sc))
                else:
                    tokens.append(Token(TokenType.AMP, '&', sl, sc))
            elif ch == '|':
                self._advance()
                if self._peek() == '|':
                    self._advance(); tokens.append(Token(TokenType.OR, '||', sl, sc))
                elif self._peek() == '=':
                    self._advance(); tokens.append(Token(TokenType.PIPE_ASSIGN, '|=', sl, sc))
                elif self._peek() == '>':
                    self._advance(); tokens.append(Token(TokenType.PIPE_GT, '|>', sl, sc))
                else:
                    tokens.append(Token(TokenType.PIPE, '|', sl, sc))
            elif ch == '^':
                self._advance()
                if self._peek() == '=':
                    self._advance(); tokens.append(Token(TokenType.CARET_ASSIGN, '^=', sl, sc))
                else:
                    tokens.append(Token(TokenType.CARET, '^', sl, sc))
            elif ch == '~':
                self._advance(); tokens.append(Token(TokenType.TILDE, '~', sl, sc))
            elif ch == '?':
                self._advance()
                if self._peek() == '?':
                    self._advance()
                    if self._peek() == '=':
                        self._advance(); tokens.append(Token(TokenType.NULL_COAL_ASSIGN, '??=', sl, sc))
                    else:
                        tokens.append(Token(TokenType.NULL_COAL, '??', sl, sc))
                elif self._peek() == '.':
                    self._advance(); tokens.append(Token(TokenType.QUESTION_DOT, '?.', sl, sc))
                else:
                    tokens.append(Token(TokenType.QUESTION, '?', sl, sc))
            elif ch == '(':
                self._advance(); tokens.append(Token(TokenType.LPAREN,    '(', sl, sc))
            elif ch == ')':
                self._advance(); tokens.append(Token(TokenType.RPAREN,    ')', sl, sc))
            elif ch == '{':
                self._advance(); tokens.append(Token(TokenType.LBRACE,    '{', sl, sc))
            elif ch == '}':
                self._advance(); tokens.append(Token(TokenType.RBRACE,    '}', sl, sc))
            elif ch == '[':
                self._advance(); tokens.append(Token(TokenType.LBRACKET,  '[', sl, sc))
            elif ch == ']':
                self._advance(); tokens.append(Token(TokenType.RBRACKET,  ']', sl, sc))
            elif ch == ';':
                self._advance(); tokens.append(Token(TokenType.SEMICOLON, ';', sl, sc))
            elif ch == ',':
                self._advance(); tokens.append(Token(TokenType.COMMA,     ',', sl, sc))
            elif ch == ':':
                self._advance()
                if self._peek() == ':':
                    self._advance(); tokens.append(Token(TokenType.COLON_COLON, '::', sl, sc))
                else:
                    tokens.append(Token(TokenType.COLON, ':', sl, sc))
            elif ch == '.':
                if self._peek(1) == '.' and self._peek(2) == '=':
                    self._advance(); self._advance(); self._advance()
                    tokens.append(Token(TokenType.RANGE_INCL, '..=', sl, sc))
                elif self._peek(1) == '.':
                    self._advance(); self._advance()
                    tokens.append(Token(TokenType.RANGE,      '..', sl, sc))
                else:
                    self._advance(); tokens.append(Token(TokenType.DOT,   '.', sl, sc))
            else:
                self._error(f"Unexpected character '{ch}'")
        return tokens
