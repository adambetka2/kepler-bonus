#include "json.h"

#include "kx.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    const char *at;
    const char *end;
} Cursor;

static Json *parse_value(Cursor *c);

static void skip_space(Cursor *c) {
    while (c->at < c->end && (*c->at == ' ' || *c->at == '\n' || *c->at == '\r' || *c->at == '\t'))
        c->at++;
}

static char peek(Cursor *c) {
    skip_space(c);
    return c->at < c->end ? *c->at : '\0';
}

static void expect(Cursor *c, char symbol) {
    kx_require(peek(c) == symbol, "json: expected '%c'", symbol);
    c->at++;
}

static bool take_word(Cursor *c, const char *word) {
    size_t n = strlen(word);
    if ((size_t)(c->end - c->at) < n || strncmp(c->at, word, n) != 0)
        return false;
    c->at += n;
    return true;
}

static Json *new_node(JsonKind kind) {
    Json *node = kx_zalloc(sizeof(Json));
    node->kind = kind;
    return node;
}

static unsigned hex_value(Cursor *c) {
    unsigned value = 0;
    for (int i = 0; i < 4; i++) {
        kx_require(c->at < c->end, "json: short escape");
        char h = *c->at++;
        unsigned digit = (h >= '0' && h <= '9') ? (unsigned)(h - '0')
            : (h >= 'a' && h <= 'f')            ? (unsigned)(h - 'a' + 10)
            : (h >= 'A' && h <= 'F')            ? (unsigned)(h - 'A' + 10)
                                                : 99U;
        kx_require(digit < 16, "json: bad escape");
        value = value * 16 + digit;
    }
    return value;
}

static size_t put_utf8(char *out, unsigned code) {
    if (code < 0x80) {
        out[0] = (char)code;
        return 1;
    }
    if (code < 0x800) {
        out[0] = (char)(0xC0 | (code >> 6));
        out[1] = (char)(0x80 | (code & 0x3F));
        return 2;
    }
    out[0] = (char)(0xE0 | (code >> 12));
    out[1] = (char)(0x80 | ((code >> 6) & 0x3F));
    out[2] = (char)(0x80 | (code & 0x3F));
    return 3;
}

static char simple_escape(char e) {
    switch (e) {
    case 'n': return '\n';
    case 't': return '\t';
    case 'r': return '\r';
    case 'b': return '\b';
    case 'f': return '\f';
    default: return e;
    }
}

static const char *parse_string_text(Cursor *c) {
    expect(c, '"');
    const char *start = c->at;
    while (c->at < c->end && *c->at != '"')
        c->at += *c->at == '\\' ? 2 : 1;
    kx_require(c->at < c->end, "json: unterminated string");
    char *text = kx_alloc((size_t)(c->at - start) + 1);
    size_t n = 0;
    Cursor inner = {start, c->at};
    while (inner.at < inner.end) {
        char ch = *inner.at++;
        if (ch != '\\') {
            text[n++] = ch;
            continue;
        }
        char e = *inner.at++;
        if (e == 'u')
            n += put_utf8(text + n, hex_value(&inner));
        else
            text[n++] = simple_escape(e);
    }
    text[n] = '\0';
    c->at++;
    return text;
}

static Json *parse_number(Cursor *c) {
    char *stop = NULL;
    Json *node = new_node(JSON_NUMBER);
    node->number = strtod(c->at, &stop);
    kx_require(stop > c->at, "json: bad number");
    c->at = stop;
    return node;
}

typedef struct {
    Json **items;
    const char **keys;
    int64_t count;
    int64_t capacity;
} Builder;

static void builder_push(Builder *b, const char *key, Json *item) {
    if (b->count == b->capacity) {
        int64_t grown = b->capacity ? b->capacity * 2 : 8;
        b->items =
            kx_grow(b->items, sizeof(Json *) * (size_t)b->capacity, sizeof(Json *) * (size_t)grown);
        b->keys =
            kx_grow(b->keys, sizeof(char *) * (size_t)b->capacity, sizeof(char *) * (size_t)grown);
        b->capacity = grown;
    }
    b->keys[b->count] = key;
    b->items[b->count++] = item;
}

static Json *finish(Builder *b, JsonKind kind) {
    Json *node = new_node(kind);
    node->items = b->items;
    node->keys = b->keys;
    node->count = b->count;
    return node;
}

static Json *parse_array(Cursor *c) {
    Builder b = {0};
    expect(c, '[');
    if (peek(c) == ']') {
        c->at++;
        return finish(&b, JSON_ARRAY);
    }
    for (;;) {
        builder_push(&b, NULL, parse_value(c));
        if (peek(c) != ',')
            break;
        c->at++;
    }
    expect(c, ']');
    return finish(&b, JSON_ARRAY);
}

static Json *parse_object(Cursor *c) {
    Builder b = {0};
    expect(c, '{');
    if (peek(c) == '}') {
        c->at++;
        return finish(&b, JSON_OBJECT);
    }
    for (;;) {
        peek(c);
        const char *key = parse_string_text(c);
        expect(c, ':');
        builder_push(&b, key, parse_value(c));
        if (peek(c) != ',')
            break;
        c->at++;
    }
    expect(c, '}');
    return finish(&b, JSON_OBJECT);
}

static Json *parse_literal(Cursor *c) {
    if (take_word(c, "true") || take_word(c, "false")) {
        Json *node = new_node(JSON_BOOL);
        node->boolean = c->at[-1] == 'e' && c->at[-2] == 'u';
        return node;
    }
    if (take_word(c, "null"))
        return new_node(JSON_NULL);
    if (take_word(c, "NaN")) {
        Json *node = new_node(JSON_NUMBER);
        node->number = NAN;
        return node;
    }
    return parse_number(c);
}

static Json *parse_value(Cursor *c) {
    char next = peek(c);
    if (next == '{')
        return parse_object(c);
    if (next == '[')
        return parse_array(c);
    if (next == '"') {
        Json *node = new_node(JSON_STRING);
        node->text = parse_string_text(c);
        return node;
    }
    return parse_literal(c);
}

Json *json_parse(const char *text, size_t length) {
    Cursor c = {text, text + length};
    return parse_value(&c);
}

Json *json_get(const Json *object, const char *key) {
    if (!object || object->kind != JSON_OBJECT)
        return NULL;
    for (int64_t i = 0; i < object->count; i++)
        if (strcmp(object->keys[i], key) == 0)
            return object->items[i];
    return NULL;
}

Json *json_at(const Json *array, int64_t index) {
    kx_require(array && array->kind == JSON_ARRAY && index >= 0 && index < array->count,
        "json: index out of range");
    return array->items[index];
}

bool json_has(const Json *object, const char *key) { return json_get(object, key) != NULL; }

double json_number(const Json *object, const char *key) {
    Json *value = json_get(object, key);
    kx_require(value && value->kind == JSON_NUMBER, "json: missing number %s", key);
    return value->number;
}

double json_number_or(const Json *object, const char *key, double fallback) {
    Json *value = json_get(object, key);
    return value && value->kind == JSON_NUMBER ? value->number : fallback;
}

const char *json_string(const Json *object, const char *key) {
    Json *value = json_get(object, key);
    kx_require(value && value->kind == JSON_STRING, "json: missing string %s", key);
    return value->text;
}

static bool special_double(double value, char *buffer, size_t size) {
    if (isnan(value))
        snprintf(buffer, size, "NaN");
    else if (isinf(value))
        snprintf(buffer, size, value > 0 ? "Infinity" : "-Infinity");
    return !isfinite(value);
}

void format_double(double value, char *buffer, size_t size) {
    if (special_double(value, buffer, size))
        return;
    for (int precision = 15; precision <= 17; precision++) {
        snprintf(buffer, size, "%.*g", precision, value);
        if (strtod(buffer, NULL) == value)
            break;
    }
    if (!strpbrk(buffer, ".eni"))
        strncat(buffer, ".0", size - strlen(buffer) - 1);
}

void jo_init(JsonOut *out) {
    memset(out, 0, sizeof(*out));
    out->fresh[0] = true;
}

void jo_free(JsonOut *out) {
    free(out->data);
    memset(out, 0, sizeof(*out));
}

void jo_raw(JsonOut *out, const char *text) {
    size_t n = strlen(text);
    if (out->length + n + 1 > out->capacity) {
        size_t capacity = out->capacity ? out->capacity : 1024;
        while (capacity < out->length + n + 1)
            capacity *= 2;
        char *grown = realloc(out->data, capacity);
        kx_require(grown != NULL, "json: out of memory");
        out->data = grown;
        out->capacity = capacity;
    }
    memcpy(out->data + out->length, text, n + 1);
    out->length += n;
}

static void separate(JsonOut *out) {
    if (!out->fresh[out->depth])
        jo_raw(out, ",");
    out->fresh[out->depth] = false;
}

static void open_scope(JsonOut *out, const char *symbol) {
    separate(out);
    jo_raw(out, symbol);
    kx_require(out->depth < 63, "json: nesting too deep");
    out->fresh[++out->depth] = true;
}

void jo_begin_object(JsonOut *out) { open_scope(out, "{"); }

void jo_begin_array(JsonOut *out) { open_scope(out, "["); }

void jo_end_object(JsonOut *out) {
    out->depth--;
    jo_raw(out, "}");
}

void jo_end_array(JsonOut *out) {
    out->depth--;
    jo_raw(out, "]");
}

static void raw_string(JsonOut *out, const char *value) {
    jo_raw(out, "\"");
    char piece[8];
    for (const unsigned char *p = (const unsigned char *)value; *p; p++) {
        if (*p == '"' || *p == '\\')
            snprintf(piece, sizeof(piece), "\\%c", *p);
        else if (*p < 0x20)
            snprintf(piece, sizeof(piece), "\\u%04x", *p);
        else
            snprintf(piece, sizeof(piece), "%c", *p);
        jo_raw(out, piece);
    }
    jo_raw(out, "\"");
}

void jo_key(JsonOut *out, const char *key) {
    separate(out);
    raw_string(out, key);
    jo_raw(out, ":");
    out->fresh[out->depth] = true;
}

void jo_null(JsonOut *out) {
    separate(out);
    jo_raw(out, "null");
}

void jo_bool(JsonOut *out, bool value) {
    separate(out);
    jo_raw(out, value ? "true" : "false");
}

void jo_int(JsonOut *out, int64_t value) {
    char buffer[32];
    snprintf(buffer, sizeof(buffer), "%lld", (long long)value);
    separate(out);
    jo_raw(out, buffer);
}

void jo_double(JsonOut *out, double value) {
    if (!isfinite(value)) {
        jo_null(out);
        return;
    }
    char buffer[40];
    format_double(value, buffer, sizeof(buffer));
    separate(out);
    jo_raw(out, buffer);
}

void jo_string(JsonOut *out, const char *value) {
    separate(out);
    raw_string(out, value);
}

void jo_doubles(JsonOut *out, const double *values, int64_t count) {
    jo_begin_array(out);
    for (int64_t i = 0; i < count; i++)
        jo_double(out, values[i]);
    jo_end_array(out);
}

void jo_field_int(JsonOut *out, const char *key, int64_t value) {
    jo_key(out, key);
    jo_int(out, value);
}

void jo_field_double(JsonOut *out, const char *key, double value) {
    jo_key(out, key);
    jo_double(out, value);
}

void jo_field_string(JsonOut *out, const char *key, const char *value) {
    jo_key(out, key);
    jo_string(out, value);
}

void jo_field_bool(JsonOut *out, const char *key, bool value) {
    jo_key(out, key);
    jo_bool(out, value);
}
