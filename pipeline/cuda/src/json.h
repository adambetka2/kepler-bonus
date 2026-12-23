#ifndef KX_JSON_H
#define KX_JSON_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef enum { JSON_NULL, JSON_BOOL, JSON_NUMBER, JSON_STRING, JSON_ARRAY, JSON_OBJECT } JsonKind;

typedef struct Json Json;

struct Json {
    JsonKind kind;
    bool boolean;
    double number;
    const char *text;
    int64_t count;
    const char **keys;
    Json **items;
};

Json *json_parse(const char *text, size_t length);
Json *json_get(const Json *object, const char *key);
Json *json_at(const Json *array, int64_t index);
double json_number(const Json *object, const char *key);
double json_number_or(const Json *object, const char *key, double fallback);
const char *json_string(const Json *object, const char *key);
bool json_has(const Json *object, const char *key);

typedef struct {
    char *data;
    size_t length;
    size_t capacity;
    int depth;
    bool fresh[64];
} JsonOut;

void jo_init(JsonOut *out);
void jo_free(JsonOut *out);
void jo_raw(JsonOut *out, const char *text);
void jo_begin_object(JsonOut *out);
void jo_end_object(JsonOut *out);
void jo_begin_array(JsonOut *out);
void jo_end_array(JsonOut *out);
void jo_key(JsonOut *out, const char *key);
void jo_null(JsonOut *out);
void jo_bool(JsonOut *out, bool value);
void jo_int(JsonOut *out, int64_t value);
void jo_double(JsonOut *out, double value);
void jo_string(JsonOut *out, const char *value);
void jo_doubles(JsonOut *out, const double *values, int64_t count);

void jo_field_int(JsonOut *out, const char *key, int64_t value);
void jo_field_double(JsonOut *out, const char *key, double value);
void jo_field_string(JsonOut *out, const char *key, const char *value);
void jo_field_bool(JsonOut *out, const char *key, bool value);

void format_double(double value, char *buffer, size_t size);

#endif
