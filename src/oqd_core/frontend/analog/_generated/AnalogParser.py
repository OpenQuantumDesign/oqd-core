# Generated from AnalogParser.g4 by ANTLR 4.13.2
# encoding: utf-8
from antlr4 import *
from io import StringIO
import sys
if sys.version_info[1] > 5:
	from typing import TextIO
else:
	from typing.io import TextIO

def serializedATN():
    return [
        4,1,103,362,2,0,7,0,2,1,7,1,2,2,7,2,2,3,7,3,2,4,7,4,2,5,7,5,2,6,
        7,6,2,7,7,7,2,8,7,8,2,9,7,9,2,10,7,10,2,11,7,11,2,12,7,12,2,13,7,
        13,2,14,7,14,2,15,7,15,2,16,7,16,2,17,7,17,2,18,7,18,2,19,7,19,2,
        20,7,20,2,21,7,21,2,22,7,22,2,23,7,23,2,24,7,24,2,25,7,25,2,26,7,
        26,2,27,7,27,2,28,7,28,2,29,7,29,2,30,7,30,2,31,7,31,2,32,7,32,2,
        33,7,33,2,34,7,34,2,35,7,35,2,36,7,36,1,0,1,0,1,0,1,1,1,1,1,1,1,
        1,5,1,82,8,1,10,1,12,1,85,9,1,1,1,3,1,88,8,1,1,2,1,2,1,2,1,2,1,2,
        1,2,3,2,96,8,2,1,3,1,3,1,3,1,3,1,3,1,3,1,3,1,3,3,3,106,8,3,1,3,1,
        3,1,3,1,3,1,3,3,3,113,8,3,1,4,1,4,1,4,1,4,1,4,1,4,1,4,1,4,1,5,1,
        5,1,6,1,6,1,7,1,7,1,7,1,7,1,7,3,7,132,8,7,1,8,1,8,1,8,1,8,1,9,1,
        9,1,10,1,10,1,10,3,10,143,8,10,1,10,3,10,146,8,10,1,11,1,11,1,11,
        3,11,151,8,11,1,11,3,11,154,8,11,1,12,1,12,3,12,158,8,12,1,13,1,
        13,1,14,1,14,1,15,1,15,1,16,1,16,1,17,1,17,1,18,1,18,1,19,1,19,1,
        19,1,19,1,19,3,19,177,8,19,1,20,1,20,1,20,5,20,182,8,20,10,20,12,
        20,185,9,20,1,20,3,20,188,8,20,1,21,1,21,1,21,3,21,193,8,21,1,21,
        1,21,1,22,1,22,3,22,199,8,22,1,22,1,22,5,22,203,8,22,10,22,12,22,
        206,9,22,1,22,3,22,209,8,22,1,22,1,22,1,23,1,23,1,23,1,23,1,23,1,
        23,1,23,1,23,5,23,221,8,23,10,23,12,23,224,9,23,1,24,1,24,3,24,228,
        8,24,1,24,3,24,231,8,24,1,25,1,25,1,25,1,25,1,25,1,25,3,25,239,8,
        25,1,26,1,26,1,26,1,26,1,27,1,27,1,27,1,27,1,27,3,27,250,8,27,1,
        28,1,28,1,28,3,28,255,8,28,1,29,1,29,1,29,1,29,1,29,1,29,4,29,263,
        8,29,11,29,12,29,264,1,29,1,29,1,29,4,29,270,8,29,11,29,12,29,271,
        1,29,1,29,1,29,4,29,277,8,29,11,29,12,29,278,5,29,281,8,29,10,29,
        12,29,284,9,29,1,30,1,30,1,30,1,30,1,30,1,30,4,30,292,8,30,11,30,
        12,30,293,1,30,1,30,1,30,4,30,299,8,30,11,30,12,30,300,5,30,303,
        8,30,10,30,12,30,306,9,30,1,31,1,31,1,31,1,31,1,31,1,31,5,31,314,
        8,31,10,31,12,31,317,9,31,1,32,1,32,1,32,1,32,1,32,1,32,5,32,325,
        8,32,10,32,12,32,328,9,32,1,33,1,33,1,33,1,33,4,33,334,8,33,11,33,
        12,33,335,3,33,338,8,33,1,34,1,34,1,34,1,34,4,34,344,8,34,11,34,
        12,34,345,3,34,348,8,34,1,35,1,35,1,35,1,35,4,35,354,8,35,11,35,
        12,35,355,3,35,358,8,35,1,36,1,36,1,36,0,5,46,58,60,62,64,37,0,2,
        4,6,8,10,12,14,16,18,20,22,24,26,28,30,32,34,36,38,40,42,44,46,48,
        50,52,54,56,58,60,62,64,66,68,70,72,0,10,1,0,96,99,1,0,100,102,1,
        0,17,18,1,0,74,91,1,0,48,70,3,0,5,7,19,20,71,73,2,0,92,92,94,95,
        2,0,16,16,32,33,1,0,38,41,1,0,36,37,381,0,74,1,0,0,0,2,83,1,0,0,
        0,4,95,1,0,0,0,6,97,1,0,0,0,8,114,1,0,0,0,10,122,1,0,0,0,12,124,
        1,0,0,0,14,131,1,0,0,0,16,133,1,0,0,0,18,137,1,0,0,0,20,139,1,0,
        0,0,22,147,1,0,0,0,24,157,1,0,0,0,26,159,1,0,0,0,28,161,1,0,0,0,
        30,163,1,0,0,0,32,165,1,0,0,0,34,167,1,0,0,0,36,169,1,0,0,0,38,176,
        1,0,0,0,40,178,1,0,0,0,42,189,1,0,0,0,44,196,1,0,0,0,46,212,1,0,
        0,0,48,230,1,0,0,0,50,238,1,0,0,0,52,240,1,0,0,0,54,249,1,0,0,0,
        56,254,1,0,0,0,58,256,1,0,0,0,60,285,1,0,0,0,62,307,1,0,0,0,64,318,
        1,0,0,0,66,337,1,0,0,0,68,347,1,0,0,0,70,357,1,0,0,0,72,359,1,0,
        0,0,74,75,3,2,1,0,75,76,5,0,0,1,76,1,1,0,0,0,77,78,3,4,2,0,78,79,
        5,2,0,0,79,82,1,0,0,0,80,82,5,2,0,0,81,77,1,0,0,0,81,80,1,0,0,0,
        82,85,1,0,0,0,83,81,1,0,0,0,83,84,1,0,0,0,84,87,1,0,0,0,85,83,1,
        0,0,0,86,88,3,4,2,0,87,86,1,0,0,0,87,88,1,0,0,0,88,3,1,0,0,0,89,
        96,3,16,8,0,90,96,3,8,4,0,91,96,3,6,3,0,92,96,3,10,5,0,93,96,3,12,
        6,0,94,96,3,72,36,0,95,89,1,0,0,0,95,90,1,0,0,0,95,91,1,0,0,0,95,
        92,1,0,0,0,95,93,1,0,0,0,95,94,1,0,0,0,96,5,1,0,0,0,97,98,5,8,0,
        0,98,99,5,24,0,0,99,100,3,72,36,0,100,101,5,25,0,0,101,102,5,28,
        0,0,102,103,3,2,1,0,103,112,5,29,0,0,104,106,5,2,0,0,105,104,1,0,
        0,0,105,106,1,0,0,0,106,107,1,0,0,0,107,108,5,9,0,0,108,109,5,28,
        0,0,109,110,3,2,1,0,110,111,5,29,0,0,111,113,1,0,0,0,112,105,1,0,
        0,0,112,113,1,0,0,0,113,7,1,0,0,0,114,115,5,10,0,0,115,116,5,24,
        0,0,116,117,3,72,36,0,117,118,5,25,0,0,118,119,5,28,0,0,119,120,
        3,2,1,0,120,121,5,29,0,0,121,9,1,0,0,0,122,123,5,11,0,0,123,11,1,
        0,0,0,124,125,5,12,0,0,125,13,1,0,0,0,126,132,3,24,12,0,127,132,
        3,50,25,0,128,132,3,26,13,0,129,132,3,44,22,0,130,132,3,42,21,0,
        131,126,1,0,0,0,131,127,1,0,0,0,131,128,1,0,0,0,131,129,1,0,0,0,
        131,130,1,0,0,0,132,15,1,0,0,0,133,134,5,103,0,0,134,135,5,35,0,
        0,135,136,3,72,36,0,136,17,1,0,0,0,137,138,5,103,0,0,138,19,1,0,
        0,0,139,145,7,0,0,0,140,142,5,24,0,0,141,143,3,40,20,0,142,141,1,
        0,0,0,142,143,1,0,0,0,143,144,1,0,0,0,144,146,5,25,0,0,145,140,1,
        0,0,0,145,146,1,0,0,0,146,21,1,0,0,0,147,153,7,1,0,0,148,150,5,24,
        0,0,149,151,3,40,20,0,150,149,1,0,0,0,150,151,1,0,0,0,151,152,1,
        0,0,0,152,154,5,25,0,0,153,148,1,0,0,0,153,154,1,0,0,0,154,23,1,
        0,0,0,155,158,3,20,10,0,156,158,3,22,11,0,157,155,1,0,0,0,157,156,
        1,0,0,0,158,25,1,0,0,0,159,160,7,2,0,0,160,27,1,0,0,0,161,162,7,
        3,0,0,162,29,1,0,0,0,163,164,7,4,0,0,164,31,1,0,0,0,165,166,7,5,
        0,0,166,33,1,0,0,0,167,168,7,6,0,0,168,35,1,0,0,0,169,170,5,93,0,
        0,170,37,1,0,0,0,171,177,3,30,15,0,172,177,3,32,16,0,173,177,3,34,
        17,0,174,177,3,36,18,0,175,177,3,28,14,0,176,171,1,0,0,0,176,172,
        1,0,0,0,176,173,1,0,0,0,176,174,1,0,0,0,176,175,1,0,0,0,177,39,1,
        0,0,0,178,183,3,72,36,0,179,180,5,23,0,0,180,182,3,72,36,0,181,179,
        1,0,0,0,182,185,1,0,0,0,183,181,1,0,0,0,183,184,1,0,0,0,184,187,
        1,0,0,0,185,183,1,0,0,0,186,188,5,23,0,0,187,186,1,0,0,0,187,188,
        1,0,0,0,188,41,1,0,0,0,189,190,3,38,19,0,190,192,5,24,0,0,191,193,
        3,40,20,0,192,191,1,0,0,0,192,193,1,0,0,0,193,194,1,0,0,0,194,195,
        5,25,0,0,195,43,1,0,0,0,196,198,5,26,0,0,197,199,3,72,36,0,198,197,
        1,0,0,0,198,199,1,0,0,0,199,204,1,0,0,0,200,201,5,23,0,0,201,203,
        3,72,36,0,202,200,1,0,0,0,203,206,1,0,0,0,204,202,1,0,0,0,204,205,
        1,0,0,0,205,208,1,0,0,0,206,204,1,0,0,0,207,209,5,23,0,0,208,207,
        1,0,0,0,208,209,1,0,0,0,209,210,1,0,0,0,210,211,5,27,0,0,211,45,
        1,0,0,0,212,213,6,23,-1,0,213,214,3,14,7,0,214,222,1,0,0,0,215,216,
        10,1,0,0,216,217,5,26,0,0,217,218,3,72,36,0,218,219,5,27,0,0,219,
        221,1,0,0,0,220,215,1,0,0,0,221,224,1,0,0,0,222,220,1,0,0,0,222,
        223,1,0,0,0,223,47,1,0,0,0,224,222,1,0,0,0,225,231,5,46,0,0,226,
        228,5,46,0,0,227,226,1,0,0,0,227,228,1,0,0,0,228,229,1,0,0,0,229,
        231,5,47,0,0,230,225,1,0,0,0,230,227,1,0,0,0,231,49,1,0,0,0,232,
        239,5,43,0,0,233,239,5,44,0,0,234,239,5,45,0,0,235,239,3,48,24,0,
        236,239,3,18,9,0,237,239,3,52,26,0,238,232,1,0,0,0,238,233,1,0,0,
        0,238,234,1,0,0,0,238,235,1,0,0,0,238,236,1,0,0,0,238,237,1,0,0,
        0,239,51,1,0,0,0,240,241,5,24,0,0,241,242,3,72,36,0,242,243,5,25,
        0,0,243,53,1,0,0,0,244,250,3,46,23,0,245,246,3,46,23,0,246,247,5,
        34,0,0,247,248,3,56,28,0,248,250,1,0,0,0,249,244,1,0,0,0,249,245,
        1,0,0,0,250,55,1,0,0,0,251,255,3,54,27,0,252,253,7,7,0,0,253,255,
        3,56,28,0,254,251,1,0,0,0,254,252,1,0,0,0,255,57,1,0,0,0,256,257,
        6,29,-1,0,257,258,3,56,28,0,258,282,1,0,0,0,259,262,10,3,0,0,260,
        261,5,30,0,0,261,263,3,56,28,0,262,260,1,0,0,0,263,264,1,0,0,0,264,
        262,1,0,0,0,264,265,1,0,0,0,265,281,1,0,0,0,266,269,10,2,0,0,267,
        268,5,31,0,0,268,270,3,56,28,0,269,267,1,0,0,0,270,271,1,0,0,0,271,
        269,1,0,0,0,271,272,1,0,0,0,272,281,1,0,0,0,273,276,10,1,0,0,274,
        275,5,42,0,0,275,277,3,56,28,0,276,274,1,0,0,0,277,278,1,0,0,0,278,
        276,1,0,0,0,278,279,1,0,0,0,279,281,1,0,0,0,280,259,1,0,0,0,280,
        266,1,0,0,0,280,273,1,0,0,0,281,284,1,0,0,0,282,280,1,0,0,0,282,
        283,1,0,0,0,283,59,1,0,0,0,284,282,1,0,0,0,285,286,6,30,-1,0,286,
        287,3,58,29,0,287,304,1,0,0,0,288,291,10,2,0,0,289,290,5,32,0,0,
        290,292,3,58,29,0,291,289,1,0,0,0,292,293,1,0,0,0,293,291,1,0,0,
        0,293,294,1,0,0,0,294,303,1,0,0,0,295,298,10,1,0,0,296,297,5,33,
        0,0,297,299,3,58,29,0,298,296,1,0,0,0,299,300,1,0,0,0,300,298,1,
        0,0,0,300,301,1,0,0,0,301,303,1,0,0,0,302,288,1,0,0,0,302,295,1,
        0,0,0,303,306,1,0,0,0,304,302,1,0,0,0,304,305,1,0,0,0,305,61,1,0,
        0,0,306,304,1,0,0,0,307,308,6,31,-1,0,308,309,3,60,30,0,309,315,
        1,0,0,0,310,311,10,1,0,0,311,312,7,8,0,0,312,314,3,60,30,0,313,310,
        1,0,0,0,314,317,1,0,0,0,315,313,1,0,0,0,315,316,1,0,0,0,316,63,1,
        0,0,0,317,315,1,0,0,0,318,319,6,32,-1,0,319,320,3,62,31,0,320,326,
        1,0,0,0,321,322,10,1,0,0,322,323,7,9,0,0,323,325,3,62,31,0,324,321,
        1,0,0,0,325,328,1,0,0,0,326,324,1,0,0,0,326,327,1,0,0,0,327,65,1,
        0,0,0,328,326,1,0,0,0,329,338,3,64,32,0,330,333,3,64,32,0,331,332,
        5,13,0,0,332,334,3,64,32,0,333,331,1,0,0,0,334,335,1,0,0,0,335,333,
        1,0,0,0,335,336,1,0,0,0,336,338,1,0,0,0,337,329,1,0,0,0,337,330,
        1,0,0,0,338,67,1,0,0,0,339,348,3,66,33,0,340,343,3,66,33,0,341,342,
        5,15,0,0,342,344,3,66,33,0,343,341,1,0,0,0,344,345,1,0,0,0,345,343,
        1,0,0,0,345,346,1,0,0,0,346,348,1,0,0,0,347,339,1,0,0,0,347,340,
        1,0,0,0,348,69,1,0,0,0,349,358,3,68,34,0,350,353,3,68,34,0,351,352,
        5,14,0,0,352,354,3,68,34,0,353,351,1,0,0,0,354,355,1,0,0,0,355,353,
        1,0,0,0,355,356,1,0,0,0,356,358,1,0,0,0,357,349,1,0,0,0,357,350,
        1,0,0,0,358,71,1,0,0,0,359,360,3,70,35,0,360,73,1,0,0,0,42,81,83,
        87,95,105,112,131,142,145,150,153,157,176,183,187,192,198,204,208,
        222,227,230,238,249,254,264,271,278,280,282,293,300,302,304,315,
        326,335,337,345,347,355,357
    ]

class AnalogParser ( Parser ):

    grammarFileName = "AnalogParser.g4"

    atn = ATNDeserializer().deserialize(serializedATN())

    decisionsToDFA = [ DFA(ds, i) for i, ds in enumerate(atn.decisionToState) ]

    sharedContextCache = PredictionContextCache()

    literalNames = [ "<INVALID>", "<INVALID>", "<INVALID>", "<INVALID>", 
                     "<INVALID>", "'evolve'", "'measure'", "'initialize'", 
                     "'if'", "'else'", "'while'", "'break'", "'continue'", 
                     "<INVALID>", "<INVALID>", "<INVALID>", "<INVALID>", 
                     "'true'", "'false'", "'qreg'", "<INVALID>", "':'", 
                     "';'", "','", "'('", "')'", "'['", "']'", "'{'", "'}'", 
                     "'*'", "'/'", "'+'", "'-'", "<INVALID>", "'='", "'=='", 
                     "'!='", "'<'", "'<='", "'>'", "'>='", "'@'", "<INVALID>", 
                     "<INVALID>", "<INVALID>", "<INVALID>", "<INVALID>", 
                     "'min'", "'max'", "'abs'", "'sin'", "'cos'", "'tan'", 
                     "'exp'", "'log'", "'sinh'", "'cosh'", "'tanh'", "'atan'", 
                     "'acos'", "'asin'", "'atanh'", "'asinh'", "'acosh'", 
                     "'heaviside'", "'conj'", "'real'", "'imag'", "'atan2'", 
                     "'round'", "'dag'", "'commutator'", "'acommutator'", 
                     "'_pos'", "'_neg'", "'_add'", "'_sub'", "'_mul'", "'_div'", 
                     "'_pow'", "'_kron'", "'_eq'", "'_neq'", "'_lt'", "'_leq'", 
                     "'_gt'", "'_geq'", "'_and'", "'_or'", "'_xor'", "'_not'", 
                     "'range'", "'print'", "'len'", "'flatten'", "'%I'", 
                     "'%X'", "'%Y'", "'%Z'", "'%C'", "'%A'", "'%J'" ]

    symbolicNames = [ "<INVALID>", "WHITESPACE", "EOL", "NEWLINE", "COMMENT", 
                      "EVOLVE", "MEASURE", "INITIALIZE", "IF", "ELSE", "WHILE", 
                      "BREAK", "CONTINUE", "AND", "OR", "XOR", "NOT", "TRUE", 
                      "FALSE", "QUANTUMREGISTER", "MODEREGISTER", "COLON", 
                      "SEMICOLON", "COMMA", "LBRACKET", "RBRACKET", "SQUARELBRACKET", 
                      "SQUARERBRACKET", "LBRACE", "RBRACE", "MULT", "DIV", 
                      "PLUS", "MINUS", "POWER", "ASSIGN", "EQ", "NEQ", "LT", 
                      "LEQ", "GT", "GEQ", "AT", "INT", "FLOAT", "MATH_VAR", 
                      "REAL_PART", "IMAG_PART", "MIN", "MAX", "ABS", "SIN", 
                      "COS", "TAN", "EXP", "LOG", "SINH", "COSH", "TANH", 
                      "ATAN", "ACOS", "ASIN", "ATANH", "ASINH", "ACOSH", 
                      "HEAVISIDE", "CONJ", "REAL", "IMAG_FN", "ATAN2", "ROUND", 
                      "DAG", "COMMUTATOR", "ANTICOMMUTATOR", "POSF", "NEGF", 
                      "ADDF", "SUBF", "MULF", "DIVF", "POWF", "KRONF", "EQF", 
                      "NEQF", "LTF", "LEQF", "GTF", "GEQF", "ANDF", "ORF", 
                      "XORF", "NOTF", "RANGE", "PRINT", "LENGTH", "FLATTEN", 
                      "PAULI_I", "PAULI_X", "PAULI_Y", "PAULI_Z", "CREATION", 
                      "ANNIHILATION", "IDENTITY_OP", "ID" ]

    RULE_program = 0
    RULE_block = 1
    RULE_statement = 2
    RULE_ifelse_stmt = 3
    RULE_while_stmt = 4
    RULE_break_stmt = 5
    RULE_continue_stmt = 6
    RULE_terminal = 7
    RULE_declaration = 8
    RULE_access = 9
    RULE_pauli_op = 10
    RULE_ladder_op = 11
    RULE_operator_terminal = 12
    RULE_bool_literal = 13
    RULE_arith_func = 14
    RULE_math_func = 15
    RULE_quantum_func = 16
    RULE_list_func = 17
    RULE_misc_func = 18
    RULE_func_names = 19
    RULE_args = 20
    RULE_func = 21
    RULE_analog_list = 22
    RULE_iexpr = 23
    RULE_complex = 24
    RULE_math_terminal = 25
    RULE_pexpr = 26
    RULE_eexpr = 27
    RULE_uexpr = 28
    RULE_mexpr = 29
    RULE_aexpr = 30
    RULE_cexpr = 31
    RULE_eqexpr = 32
    RULE_andexpr = 33
    RULE_xorexpr = 34
    RULE_orexpr = 35
    RULE_expr = 36

    ruleNames =  [ "program", "block", "statement", "ifelse_stmt", "while_stmt", 
                   "break_stmt", "continue_stmt", "terminal", "declaration", 
                   "access", "pauli_op", "ladder_op", "operator_terminal", 
                   "bool_literal", "arith_func", "math_func", "quantum_func", 
                   "list_func", "misc_func", "func_names", "args", "func", 
                   "analog_list", "iexpr", "complex", "math_terminal", "pexpr", 
                   "eexpr", "uexpr", "mexpr", "aexpr", "cexpr", "eqexpr", 
                   "andexpr", "xorexpr", "orexpr", "expr" ]

    EOF = Token.EOF
    WHITESPACE=1
    EOL=2
    NEWLINE=3
    COMMENT=4
    EVOLVE=5
    MEASURE=6
    INITIALIZE=7
    IF=8
    ELSE=9
    WHILE=10
    BREAK=11
    CONTINUE=12
    AND=13
    OR=14
    XOR=15
    NOT=16
    TRUE=17
    FALSE=18
    QUANTUMREGISTER=19
    MODEREGISTER=20
    COLON=21
    SEMICOLON=22
    COMMA=23
    LBRACKET=24
    RBRACKET=25
    SQUARELBRACKET=26
    SQUARERBRACKET=27
    LBRACE=28
    RBRACE=29
    MULT=30
    DIV=31
    PLUS=32
    MINUS=33
    POWER=34
    ASSIGN=35
    EQ=36
    NEQ=37
    LT=38
    LEQ=39
    GT=40
    GEQ=41
    AT=42
    INT=43
    FLOAT=44
    MATH_VAR=45
    REAL_PART=46
    IMAG_PART=47
    MIN=48
    MAX=49
    ABS=50
    SIN=51
    COS=52
    TAN=53
    EXP=54
    LOG=55
    SINH=56
    COSH=57
    TANH=58
    ATAN=59
    ACOS=60
    ASIN=61
    ATANH=62
    ASINH=63
    ACOSH=64
    HEAVISIDE=65
    CONJ=66
    REAL=67
    IMAG_FN=68
    ATAN2=69
    ROUND=70
    DAG=71
    COMMUTATOR=72
    ANTICOMMUTATOR=73
    POSF=74
    NEGF=75
    ADDF=76
    SUBF=77
    MULF=78
    DIVF=79
    POWF=80
    KRONF=81
    EQF=82
    NEQF=83
    LTF=84
    LEQF=85
    GTF=86
    GEQF=87
    ANDF=88
    ORF=89
    XORF=90
    NOTF=91
    RANGE=92
    PRINT=93
    LENGTH=94
    FLATTEN=95
    PAULI_I=96
    PAULI_X=97
    PAULI_Y=98
    PAULI_Z=99
    CREATION=100
    ANNIHILATION=101
    IDENTITY_OP=102
    ID=103

    def __init__(self, input:TokenStream, output:TextIO = sys.stdout):
        super().__init__(input, output)
        self.checkVersion("4.13.2")
        self._interp = ParserATNSimulator(self, self.atn, self.decisionsToDFA, self.sharedContextCache)
        self._predicates = None




    class ProgramContext(ParserRuleContext):
        __slots__ = 'parser'

        def __init__(self, parser, parent:ParserRuleContext=None, invokingState:int=-1):
            super().__init__(parent, invokingState)
            self.parser = parser

        def block(self):
            return self.getTypedRuleContext(AnalogParser.BlockContext,0)


        def EOF(self):
            return self.getToken(AnalogParser.EOF, 0)

        def getRuleIndex(self):
            return AnalogParser.RULE_program

        def enterRule(self, listener:ParseTreeListener):
            if hasattr( listener, "enterProgram" ):
                listener.enterProgram(self)

        def exitRule(self, listener:ParseTreeListener):
            if hasattr( listener, "exitProgram" ):
                listener.exitProgram(self)

        def accept(self, visitor:ParseTreeVisitor):
            if hasattr( visitor, "visitProgram" ):
                return visitor.visitProgram(self)
            else:
                return visitor.visitChildren(self)




    def program(self):

        localctx = AnalogParser.ProgramContext(self, self._ctx, self.state)
        self.enterRule(localctx, 0, self.RULE_program)
        try:
            self.enterOuterAlt(localctx, 1)
            self.state = 74
            self.block()
            self.state = 75
            self.match(AnalogParser.EOF)
        except RecognitionException as re:
            localctx.exception = re
            self._errHandler.reportError(self, re)
            self._errHandler.recover(self, re)
        finally:
            self.exitRule()
        return localctx


    class BlockContext(ParserRuleContext):
        __slots__ = 'parser'

        def __init__(self, parser, parent:ParserRuleContext=None, invokingState:int=-1):
            super().__init__(parent, invokingState)
            self.parser = parser

        def statement(self, i:int=None):
            if i is None:
                return self.getTypedRuleContexts(AnalogParser.StatementContext)
            else:
                return self.getTypedRuleContext(AnalogParser.StatementContext,i)


        def EOL(self, i:int=None):
            if i is None:
                return self.getTokens(AnalogParser.EOL)
            else:
                return self.getToken(AnalogParser.EOL, i)

        def getRuleIndex(self):
            return AnalogParser.RULE_block

        def enterRule(self, listener:ParseTreeListener):
            if hasattr( listener, "enterBlock" ):
                listener.enterBlock(self)

        def exitRule(self, listener:ParseTreeListener):
            if hasattr( listener, "exitBlock" ):
                listener.exitBlock(self)

        def accept(self, visitor:ParseTreeVisitor):
            if hasattr( visitor, "visitBlock" ):
                return visitor.visitBlock(self)
            else:
                return visitor.visitChildren(self)




    def block(self):

        localctx = AnalogParser.BlockContext(self, self._ctx, self.state)
        self.enterRule(localctx, 2, self.RULE_block)
        self._la = 0 # Token type
        try:
            self.enterOuterAlt(localctx, 1)
            self.state = 83
            self._errHandler.sync(self)
            _alt = self._interp.adaptivePredict(self._input,1,self._ctx)
            while _alt!=2 and _alt!=ATN.INVALID_ALT_NUMBER:
                if _alt==1:
                    self.state = 81
                    self._errHandler.sync(self)
                    token = self._input.LA(1)
                    if token in [5, 6, 7, 8, 10, 11, 12, 16, 17, 18, 19, 20, 24, 26, 32, 33, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103]:
                        self.state = 77
                        self.statement()
                        self.state = 78
                        self.match(AnalogParser.EOL)
                        pass
                    elif token in [2]:
                        self.state = 80
                        self.match(AnalogParser.EOL)
                        pass
                    else:
                        raise NoViableAltException(self)
             
                self.state = 85
                self._errHandler.sync(self)
                _alt = self._interp.adaptivePredict(self._input,1,self._ctx)

            self.state = 87
            self._errHandler.sync(self)
            _la = self._input.LA(1)
            if (((_la) & ~0x3f) == 0 and ((1 << _la) & -8783122194976) != 0) or ((((_la - 64)) & ~0x3f) == 0 and ((1 << (_la - 64)) & 1099511627775) != 0):
                self.state = 86
                self.statement()


        except RecognitionException as re:
            localctx.exception = re
            self._errHandler.reportError(self, re)
            self._errHandler.recover(self, re)
        finally:
            self.exitRule()
        return localctx


    class StatementContext(ParserRuleContext):
        __slots__ = 'parser'

        def __init__(self, parser, parent:ParserRuleContext=None, invokingState:int=-1):
            super().__init__(parent, invokingState)
            self.parser = parser

        def declaration(self):
            return self.getTypedRuleContext(AnalogParser.DeclarationContext,0)


        def while_stmt(self):
            return self.getTypedRuleContext(AnalogParser.While_stmtContext,0)


        def ifelse_stmt(self):
            return self.getTypedRuleContext(AnalogParser.Ifelse_stmtContext,0)


        def break_stmt(self):
            return self.getTypedRuleContext(AnalogParser.Break_stmtContext,0)


        def continue_stmt(self):
            return self.getTypedRuleContext(AnalogParser.Continue_stmtContext,0)


        def expr(self):
            return self.getTypedRuleContext(AnalogParser.ExprContext,0)


        def getRuleIndex(self):
            return AnalogParser.RULE_statement

        def enterRule(self, listener:ParseTreeListener):
            if hasattr( listener, "enterStatement" ):
                listener.enterStatement(self)

        def exitRule(self, listener:ParseTreeListener):
            if hasattr( listener, "exitStatement" ):
                listener.exitStatement(self)

        def accept(self, visitor:ParseTreeVisitor):
            if hasattr( visitor, "visitStatement" ):
                return visitor.visitStatement(self)
            else:
                return visitor.visitChildren(self)




    def statement(self):

        localctx = AnalogParser.StatementContext(self, self._ctx, self.state)
        self.enterRule(localctx, 4, self.RULE_statement)
        try:
            self.state = 95
            self._errHandler.sync(self)
            la_ = self._interp.adaptivePredict(self._input,3,self._ctx)
            if la_ == 1:
                self.enterOuterAlt(localctx, 1)
                self.state = 89
                self.declaration()
                pass

            elif la_ == 2:
                self.enterOuterAlt(localctx, 2)
                self.state = 90
                self.while_stmt()
                pass

            elif la_ == 3:
                self.enterOuterAlt(localctx, 3)
                self.state = 91
                self.ifelse_stmt()
                pass

            elif la_ == 4:
                self.enterOuterAlt(localctx, 4)
                self.state = 92
                self.break_stmt()
                pass

            elif la_ == 5:
                self.enterOuterAlt(localctx, 5)
                self.state = 93
                self.continue_stmt()
                pass

            elif la_ == 6:
                self.enterOuterAlt(localctx, 6)
                self.state = 94
                self.expr()
                pass


        except RecognitionException as re:
            localctx.exception = re
            self._errHandler.reportError(self, re)
            self._errHandler.recover(self, re)
        finally:
            self.exitRule()
        return localctx


    class Ifelse_stmtContext(ParserRuleContext):
        __slots__ = 'parser'

        def __init__(self, parser, parent:ParserRuleContext=None, invokingState:int=-1):
            super().__init__(parent, invokingState)
            self.parser = parser

        def IF(self):
            return self.getToken(AnalogParser.IF, 0)

        def LBRACKET(self):
            return self.getToken(AnalogParser.LBRACKET, 0)

        def expr(self):
            return self.getTypedRuleContext(AnalogParser.ExprContext,0)


        def RBRACKET(self):
            return self.getToken(AnalogParser.RBRACKET, 0)

        def LBRACE(self, i:int=None):
            if i is None:
                return self.getTokens(AnalogParser.LBRACE)
            else:
                return self.getToken(AnalogParser.LBRACE, i)

        def block(self, i:int=None):
            if i is None:
                return self.getTypedRuleContexts(AnalogParser.BlockContext)
            else:
                return self.getTypedRuleContext(AnalogParser.BlockContext,i)


        def RBRACE(self, i:int=None):
            if i is None:
                return self.getTokens(AnalogParser.RBRACE)
            else:
                return self.getToken(AnalogParser.RBRACE, i)

        def ELSE(self):
            return self.getToken(AnalogParser.ELSE, 0)

        def EOL(self):
            return self.getToken(AnalogParser.EOL, 0)

        def getRuleIndex(self):
            return AnalogParser.RULE_ifelse_stmt

        def enterRule(self, listener:ParseTreeListener):
            if hasattr( listener, "enterIfelse_stmt" ):
                listener.enterIfelse_stmt(self)

        def exitRule(self, listener:ParseTreeListener):
            if hasattr( listener, "exitIfelse_stmt" ):
                listener.exitIfelse_stmt(self)

        def accept(self, visitor:ParseTreeVisitor):
            if hasattr( visitor, "visitIfelse_stmt" ):
                return visitor.visitIfelse_stmt(self)
            else:
                return visitor.visitChildren(self)




    def ifelse_stmt(self):

        localctx = AnalogParser.Ifelse_stmtContext(self, self._ctx, self.state)
        self.enterRule(localctx, 6, self.RULE_ifelse_stmt)
        self._la = 0 # Token type
        try:
            self.enterOuterAlt(localctx, 1)
            self.state = 97
            self.match(AnalogParser.IF)
            self.state = 98
            self.match(AnalogParser.LBRACKET)
            self.state = 99
            self.expr()
            self.state = 100
            self.match(AnalogParser.RBRACKET)
            self.state = 101
            self.match(AnalogParser.LBRACE)
            self.state = 102
            self.block()
            self.state = 103
            self.match(AnalogParser.RBRACE)
            self.state = 112
            self._errHandler.sync(self)
            la_ = self._interp.adaptivePredict(self._input,5,self._ctx)
            if la_ == 1:
                self.state = 105
                self._errHandler.sync(self)
                _la = self._input.LA(1)
                if _la==2:
                    self.state = 104
                    self.match(AnalogParser.EOL)


                self.state = 107
                self.match(AnalogParser.ELSE)
                self.state = 108
                self.match(AnalogParser.LBRACE)
                self.state = 109
                self.block()
                self.state = 110
                self.match(AnalogParser.RBRACE)


        except RecognitionException as re:
            localctx.exception = re
            self._errHandler.reportError(self, re)
            self._errHandler.recover(self, re)
        finally:
            self.exitRule()
        return localctx


    class While_stmtContext(ParserRuleContext):
        __slots__ = 'parser'

        def __init__(self, parser, parent:ParserRuleContext=None, invokingState:int=-1):
            super().__init__(parent, invokingState)
            self.parser = parser

        def WHILE(self):
            return self.getToken(AnalogParser.WHILE, 0)

        def LBRACKET(self):
            return self.getToken(AnalogParser.LBRACKET, 0)

        def expr(self):
            return self.getTypedRuleContext(AnalogParser.ExprContext,0)


        def RBRACKET(self):
            return self.getToken(AnalogParser.RBRACKET, 0)

        def LBRACE(self):
            return self.getToken(AnalogParser.LBRACE, 0)

        def block(self):
            return self.getTypedRuleContext(AnalogParser.BlockContext,0)


        def RBRACE(self):
            return self.getToken(AnalogParser.RBRACE, 0)

        def getRuleIndex(self):
            return AnalogParser.RULE_while_stmt

        def enterRule(self, listener:ParseTreeListener):
            if hasattr( listener, "enterWhile_stmt" ):
                listener.enterWhile_stmt(self)

        def exitRule(self, listener:ParseTreeListener):
            if hasattr( listener, "exitWhile_stmt" ):
                listener.exitWhile_stmt(self)

        def accept(self, visitor:ParseTreeVisitor):
            if hasattr( visitor, "visitWhile_stmt" ):
                return visitor.visitWhile_stmt(self)
            else:
                return visitor.visitChildren(self)




    def while_stmt(self):

        localctx = AnalogParser.While_stmtContext(self, self._ctx, self.state)
        self.enterRule(localctx, 8, self.RULE_while_stmt)
        try:
            self.enterOuterAlt(localctx, 1)
            self.state = 114
            self.match(AnalogParser.WHILE)
            self.state = 115
            self.match(AnalogParser.LBRACKET)
            self.state = 116
            self.expr()
            self.state = 117
            self.match(AnalogParser.RBRACKET)
            self.state = 118
            self.match(AnalogParser.LBRACE)
            self.state = 119
            self.block()
            self.state = 120
            self.match(AnalogParser.RBRACE)
        except RecognitionException as re:
            localctx.exception = re
            self._errHandler.reportError(self, re)
            self._errHandler.recover(self, re)
        finally:
            self.exitRule()
        return localctx


    class Break_stmtContext(ParserRuleContext):
        __slots__ = 'parser'

        def __init__(self, parser, parent:ParserRuleContext=None, invokingState:int=-1):
            super().__init__(parent, invokingState)
            self.parser = parser

        def BREAK(self):
            return self.getToken(AnalogParser.BREAK, 0)

        def getRuleIndex(self):
            return AnalogParser.RULE_break_stmt

        def enterRule(self, listener:ParseTreeListener):
            if hasattr( listener, "enterBreak_stmt" ):
                listener.enterBreak_stmt(self)

        def exitRule(self, listener:ParseTreeListener):
            if hasattr( listener, "exitBreak_stmt" ):
                listener.exitBreak_stmt(self)

        def accept(self, visitor:ParseTreeVisitor):
            if hasattr( visitor, "visitBreak_stmt" ):
                return visitor.visitBreak_stmt(self)
            else:
                return visitor.visitChildren(self)




    def break_stmt(self):

        localctx = AnalogParser.Break_stmtContext(self, self._ctx, self.state)
        self.enterRule(localctx, 10, self.RULE_break_stmt)
        try:
            self.enterOuterAlt(localctx, 1)
            self.state = 122
            self.match(AnalogParser.BREAK)
        except RecognitionException as re:
            localctx.exception = re
            self._errHandler.reportError(self, re)
            self._errHandler.recover(self, re)
        finally:
            self.exitRule()
        return localctx


    class Continue_stmtContext(ParserRuleContext):
        __slots__ = 'parser'

        def __init__(self, parser, parent:ParserRuleContext=None, invokingState:int=-1):
            super().__init__(parent, invokingState)
            self.parser = parser

        def CONTINUE(self):
            return self.getToken(AnalogParser.CONTINUE, 0)

        def getRuleIndex(self):
            return AnalogParser.RULE_continue_stmt

        def enterRule(self, listener:ParseTreeListener):
            if hasattr( listener, "enterContinue_stmt" ):
                listener.enterContinue_stmt(self)

        def exitRule(self, listener:ParseTreeListener):
            if hasattr( listener, "exitContinue_stmt" ):
                listener.exitContinue_stmt(self)

        def accept(self, visitor:ParseTreeVisitor):
            if hasattr( visitor, "visitContinue_stmt" ):
                return visitor.visitContinue_stmt(self)
            else:
                return visitor.visitChildren(self)




    def continue_stmt(self):

        localctx = AnalogParser.Continue_stmtContext(self, self._ctx, self.state)
        self.enterRule(localctx, 12, self.RULE_continue_stmt)
        try:
            self.enterOuterAlt(localctx, 1)
            self.state = 124
            self.match(AnalogParser.CONTINUE)
        except RecognitionException as re:
            localctx.exception = re
            self._errHandler.reportError(self, re)
            self._errHandler.recover(self, re)
        finally:
            self.exitRule()
        return localctx


    class TerminalContext(ParserRuleContext):
        __slots__ = 'parser'

        def __init__(self, parser, parent:ParserRuleContext=None, invokingState:int=-1):
            super().__init__(parent, invokingState)
            self.parser = parser

        def operator_terminal(self):
            return self.getTypedRuleContext(AnalogParser.Operator_terminalContext,0)


        def math_terminal(self):
            return self.getTypedRuleContext(AnalogParser.Math_terminalContext,0)


        def bool_literal(self):
            return self.getTypedRuleContext(AnalogParser.Bool_literalContext,0)


        def analog_list(self):
            return self.getTypedRuleContext(AnalogParser.Analog_listContext,0)


        def func(self):
            return self.getTypedRuleContext(AnalogParser.FuncContext,0)


        def getRuleIndex(self):
            return AnalogParser.RULE_terminal

        def enterRule(self, listener:ParseTreeListener):
            if hasattr( listener, "enterTerminal" ):
                listener.enterTerminal(self)

        def exitRule(self, listener:ParseTreeListener):
            if hasattr( listener, "exitTerminal" ):
                listener.exitTerminal(self)

        def accept(self, visitor:ParseTreeVisitor):
            if hasattr( visitor, "visitTerminal" ):
                return visitor.visitTerminal(self)
            else:
                return visitor.visitChildren(self)




    def terminal(self):

        localctx = AnalogParser.TerminalContext(self, self._ctx, self.state)
        self.enterRule(localctx, 14, self.RULE_terminal)
        try:
            self.state = 131
            self._errHandler.sync(self)
            token = self._input.LA(1)
            if token in [96, 97, 98, 99, 100, 101, 102]:
                self.enterOuterAlt(localctx, 1)
                self.state = 126
                self.operator_terminal()
                pass
            elif token in [24, 43, 44, 45, 46, 47, 103]:
                self.enterOuterAlt(localctx, 2)
                self.state = 127
                self.math_terminal()
                pass
            elif token in [17, 18]:
                self.enterOuterAlt(localctx, 3)
                self.state = 128
                self.bool_literal()
                pass
            elif token in [26]:
                self.enterOuterAlt(localctx, 4)
                self.state = 129
                self.analog_list()
                pass
            elif token in [5, 6, 7, 19, 20, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95]:
                self.enterOuterAlt(localctx, 5)
                self.state = 130
                self.func()
                pass
            else:
                raise NoViableAltException(self)

        except RecognitionException as re:
            localctx.exception = re
            self._errHandler.reportError(self, re)
            self._errHandler.recover(self, re)
        finally:
            self.exitRule()
        return localctx


    class DeclarationContext(ParserRuleContext):
        __slots__ = 'parser'

        def __init__(self, parser, parent:ParserRuleContext=None, invokingState:int=-1):
            super().__init__(parent, invokingState)
            self.parser = parser

        def ID(self):
            return self.getToken(AnalogParser.ID, 0)

        def ASSIGN(self):
            return self.getToken(AnalogParser.ASSIGN, 0)

        def expr(self):
            return self.getTypedRuleContext(AnalogParser.ExprContext,0)


        def getRuleIndex(self):
            return AnalogParser.RULE_declaration

        def enterRule(self, listener:ParseTreeListener):
            if hasattr( listener, "enterDeclaration" ):
                listener.enterDeclaration(self)

        def exitRule(self, listener:ParseTreeListener):
            if hasattr( listener, "exitDeclaration" ):
                listener.exitDeclaration(self)

        def accept(self, visitor:ParseTreeVisitor):
            if hasattr( visitor, "visitDeclaration" ):
                return visitor.visitDeclaration(self)
            else:
                return visitor.visitChildren(self)




    def declaration(self):

        localctx = AnalogParser.DeclarationContext(self, self._ctx, self.state)
        self.enterRule(localctx, 16, self.RULE_declaration)
        try:
            self.enterOuterAlt(localctx, 1)
            self.state = 133
            self.match(AnalogParser.ID)
            self.state = 134
            self.match(AnalogParser.ASSIGN)
            self.state = 135
            self.expr()
        except RecognitionException as re:
            localctx.exception = re
            self._errHandler.reportError(self, re)
            self._errHandler.recover(self, re)
        finally:
            self.exitRule()
        return localctx


    class AccessContext(ParserRuleContext):
        __slots__ = 'parser'

        def __init__(self, parser, parent:ParserRuleContext=None, invokingState:int=-1):
            super().__init__(parent, invokingState)
            self.parser = parser

        def ID(self):
            return self.getToken(AnalogParser.ID, 0)

        def getRuleIndex(self):
            return AnalogParser.RULE_access

        def enterRule(self, listener:ParseTreeListener):
            if hasattr( listener, "enterAccess" ):
                listener.enterAccess(self)

        def exitRule(self, listener:ParseTreeListener):
            if hasattr( listener, "exitAccess" ):
                listener.exitAccess(self)

        def accept(self, visitor:ParseTreeVisitor):
            if hasattr( visitor, "visitAccess" ):
                return visitor.visitAccess(self)
            else:
                return visitor.visitChildren(self)




    def access(self):

        localctx = AnalogParser.AccessContext(self, self._ctx, self.state)
        self.enterRule(localctx, 18, self.RULE_access)
        try:
            self.enterOuterAlt(localctx, 1)
            self.state = 137
            self.match(AnalogParser.ID)
        except RecognitionException as re:
            localctx.exception = re
            self._errHandler.reportError(self, re)
            self._errHandler.recover(self, re)
        finally:
            self.exitRule()
        return localctx


    class Pauli_opContext(ParserRuleContext):
        __slots__ = 'parser'

        def __init__(self, parser, parent:ParserRuleContext=None, invokingState:int=-1):
            super().__init__(parent, invokingState)
            self.parser = parser

        def PAULI_I(self):
            return self.getToken(AnalogParser.PAULI_I, 0)

        def PAULI_X(self):
            return self.getToken(AnalogParser.PAULI_X, 0)

        def PAULI_Y(self):
            return self.getToken(AnalogParser.PAULI_Y, 0)

        def PAULI_Z(self):
            return self.getToken(AnalogParser.PAULI_Z, 0)

        def LBRACKET(self):
            return self.getToken(AnalogParser.LBRACKET, 0)

        def RBRACKET(self):
            return self.getToken(AnalogParser.RBRACKET, 0)

        def args(self):
            return self.getTypedRuleContext(AnalogParser.ArgsContext,0)


        def getRuleIndex(self):
            return AnalogParser.RULE_pauli_op

        def enterRule(self, listener:ParseTreeListener):
            if hasattr( listener, "enterPauli_op" ):
                listener.enterPauli_op(self)

        def exitRule(self, listener:ParseTreeListener):
            if hasattr( listener, "exitPauli_op" ):
                listener.exitPauli_op(self)

        def accept(self, visitor:ParseTreeVisitor):
            if hasattr( visitor, "visitPauli_op" ):
                return visitor.visitPauli_op(self)
            else:
                return visitor.visitChildren(self)




    def pauli_op(self):

        localctx = AnalogParser.Pauli_opContext(self, self._ctx, self.state)
        self.enterRule(localctx, 20, self.RULE_pauli_op)
        self._la = 0 # Token type
        try:
            self.enterOuterAlt(localctx, 1)
            self.state = 139
            _la = self._input.LA(1)
            if not(((((_la - 96)) & ~0x3f) == 0 and ((1 << (_la - 96)) & 15) != 0)):
                self._errHandler.recoverInline(self)
            else:
                self._errHandler.reportMatch(self)
                self.consume()
            self.state = 145
            self._errHandler.sync(self)
            la_ = self._interp.adaptivePredict(self._input,8,self._ctx)
            if la_ == 1:
                self.state = 140
                self.match(AnalogParser.LBRACKET)
                self.state = 142
                self._errHandler.sync(self)
                _la = self._input.LA(1)
                if (((_la) & ~0x3f) == 0 and ((1 << _la) & -8783122202400) != 0) or ((((_la - 64)) & ~0x3f) == 0 and ((1 << (_la - 64)) & 1099511627775) != 0):
                    self.state = 141
                    self.args()


                self.state = 144
                self.match(AnalogParser.RBRACKET)


        except RecognitionException as re:
            localctx.exception = re
            self._errHandler.reportError(self, re)
            self._errHandler.recover(self, re)
        finally:
            self.exitRule()
        return localctx


    class Ladder_opContext(ParserRuleContext):
        __slots__ = 'parser'

        def __init__(self, parser, parent:ParserRuleContext=None, invokingState:int=-1):
            super().__init__(parent, invokingState)
            self.parser = parser

        def CREATION(self):
            return self.getToken(AnalogParser.CREATION, 0)

        def ANNIHILATION(self):
            return self.getToken(AnalogParser.ANNIHILATION, 0)

        def IDENTITY_OP(self):
            return self.getToken(AnalogParser.IDENTITY_OP, 0)

        def LBRACKET(self):
            return self.getToken(AnalogParser.LBRACKET, 0)

        def RBRACKET(self):
            return self.getToken(AnalogParser.RBRACKET, 0)

        def args(self):
            return self.getTypedRuleContext(AnalogParser.ArgsContext,0)


        def getRuleIndex(self):
            return AnalogParser.RULE_ladder_op

        def enterRule(self, listener:ParseTreeListener):
            if hasattr( listener, "enterLadder_op" ):
                listener.enterLadder_op(self)

        def exitRule(self, listener:ParseTreeListener):
            if hasattr( listener, "exitLadder_op" ):
                listener.exitLadder_op(self)

        def accept(self, visitor:ParseTreeVisitor):
            if hasattr( visitor, "visitLadder_op" ):
                return visitor.visitLadder_op(self)
            else:
                return visitor.visitChildren(self)




    def ladder_op(self):

        localctx = AnalogParser.Ladder_opContext(self, self._ctx, self.state)
        self.enterRule(localctx, 22, self.RULE_ladder_op)
        self._la = 0 # Token type
        try:
            self.enterOuterAlt(localctx, 1)
            self.state = 147
            _la = self._input.LA(1)
            if not(((((_la - 100)) & ~0x3f) == 0 and ((1 << (_la - 100)) & 7) != 0)):
                self._errHandler.recoverInline(self)
            else:
                self._errHandler.reportMatch(self)
                self.consume()
            self.state = 153
            self._errHandler.sync(self)
            la_ = self._interp.adaptivePredict(self._input,10,self._ctx)
            if la_ == 1:
                self.state = 148
                self.match(AnalogParser.LBRACKET)
                self.state = 150
                self._errHandler.sync(self)
                _la = self._input.LA(1)
                if (((_la) & ~0x3f) == 0 and ((1 << _la) & -8783122202400) != 0) or ((((_la - 64)) & ~0x3f) == 0 and ((1 << (_la - 64)) & 1099511627775) != 0):
                    self.state = 149
                    self.args()


                self.state = 152
                self.match(AnalogParser.RBRACKET)


        except RecognitionException as re:
            localctx.exception = re
            self._errHandler.reportError(self, re)
            self._errHandler.recover(self, re)
        finally:
            self.exitRule()
        return localctx


    class Operator_terminalContext(ParserRuleContext):
        __slots__ = 'parser'

        def __init__(self, parser, parent:ParserRuleContext=None, invokingState:int=-1):
            super().__init__(parent, invokingState)
            self.parser = parser

        def pauli_op(self):
            return self.getTypedRuleContext(AnalogParser.Pauli_opContext,0)


        def ladder_op(self):
            return self.getTypedRuleContext(AnalogParser.Ladder_opContext,0)


        def getRuleIndex(self):
            return AnalogParser.RULE_operator_terminal

        def enterRule(self, listener:ParseTreeListener):
            if hasattr( listener, "enterOperator_terminal" ):
                listener.enterOperator_terminal(self)

        def exitRule(self, listener:ParseTreeListener):
            if hasattr( listener, "exitOperator_terminal" ):
                listener.exitOperator_terminal(self)

        def accept(self, visitor:ParseTreeVisitor):
            if hasattr( visitor, "visitOperator_terminal" ):
                return visitor.visitOperator_terminal(self)
            else:
                return visitor.visitChildren(self)




    def operator_terminal(self):

        localctx = AnalogParser.Operator_terminalContext(self, self._ctx, self.state)
        self.enterRule(localctx, 24, self.RULE_operator_terminal)
        try:
            self.state = 157
            self._errHandler.sync(self)
            token = self._input.LA(1)
            if token in [96, 97, 98, 99]:
                self.enterOuterAlt(localctx, 1)
                self.state = 155
                self.pauli_op()
                pass
            elif token in [100, 101, 102]:
                self.enterOuterAlt(localctx, 2)
                self.state = 156
                self.ladder_op()
                pass
            else:
                raise NoViableAltException(self)

        except RecognitionException as re:
            localctx.exception = re
            self._errHandler.reportError(self, re)
            self._errHandler.recover(self, re)
        finally:
            self.exitRule()
        return localctx


    class Bool_literalContext(ParserRuleContext):
        __slots__ = 'parser'

        def __init__(self, parser, parent:ParserRuleContext=None, invokingState:int=-1):
            super().__init__(parent, invokingState)
            self.parser = parser

        def TRUE(self):
            return self.getToken(AnalogParser.TRUE, 0)

        def FALSE(self):
            return self.getToken(AnalogParser.FALSE, 0)

        def getRuleIndex(self):
            return AnalogParser.RULE_bool_literal

        def enterRule(self, listener:ParseTreeListener):
            if hasattr( listener, "enterBool_literal" ):
                listener.enterBool_literal(self)

        def exitRule(self, listener:ParseTreeListener):
            if hasattr( listener, "exitBool_literal" ):
                listener.exitBool_literal(self)

        def accept(self, visitor:ParseTreeVisitor):
            if hasattr( visitor, "visitBool_literal" ):
                return visitor.visitBool_literal(self)
            else:
                return visitor.visitChildren(self)




    def bool_literal(self):

        localctx = AnalogParser.Bool_literalContext(self, self._ctx, self.state)
        self.enterRule(localctx, 26, self.RULE_bool_literal)
        self._la = 0 # Token type
        try:
            self.enterOuterAlt(localctx, 1)
            self.state = 159
            _la = self._input.LA(1)
            if not(_la==17 or _la==18):
                self._errHandler.recoverInline(self)
            else:
                self._errHandler.reportMatch(self)
                self.consume()
        except RecognitionException as re:
            localctx.exception = re
            self._errHandler.reportError(self, re)
            self._errHandler.recover(self, re)
        finally:
            self.exitRule()
        return localctx


    class Arith_funcContext(ParserRuleContext):
        __slots__ = 'parser'

        def __init__(self, parser, parent:ParserRuleContext=None, invokingState:int=-1):
            super().__init__(parent, invokingState)
            self.parser = parser

        def POSF(self):
            return self.getToken(AnalogParser.POSF, 0)

        def NEGF(self):
            return self.getToken(AnalogParser.NEGF, 0)

        def ADDF(self):
            return self.getToken(AnalogParser.ADDF, 0)

        def SUBF(self):
            return self.getToken(AnalogParser.SUBF, 0)

        def MULF(self):
            return self.getToken(AnalogParser.MULF, 0)

        def DIVF(self):
            return self.getToken(AnalogParser.DIVF, 0)

        def POWF(self):
            return self.getToken(AnalogParser.POWF, 0)

        def KRONF(self):
            return self.getToken(AnalogParser.KRONF, 0)

        def EQF(self):
            return self.getToken(AnalogParser.EQF, 0)

        def NEQF(self):
            return self.getToken(AnalogParser.NEQF, 0)

        def LTF(self):
            return self.getToken(AnalogParser.LTF, 0)

        def LEQF(self):
            return self.getToken(AnalogParser.LEQF, 0)

        def GTF(self):
            return self.getToken(AnalogParser.GTF, 0)

        def GEQF(self):
            return self.getToken(AnalogParser.GEQF, 0)

        def ANDF(self):
            return self.getToken(AnalogParser.ANDF, 0)

        def ORF(self):
            return self.getToken(AnalogParser.ORF, 0)

        def XORF(self):
            return self.getToken(AnalogParser.XORF, 0)

        def NOTF(self):
            return self.getToken(AnalogParser.NOTF, 0)

        def getRuleIndex(self):
            return AnalogParser.RULE_arith_func

        def enterRule(self, listener:ParseTreeListener):
            if hasattr( listener, "enterArith_func" ):
                listener.enterArith_func(self)

        def exitRule(self, listener:ParseTreeListener):
            if hasattr( listener, "exitArith_func" ):
                listener.exitArith_func(self)

        def accept(self, visitor:ParseTreeVisitor):
            if hasattr( visitor, "visitArith_func" ):
                return visitor.visitArith_func(self)
            else:
                return visitor.visitChildren(self)




    def arith_func(self):

        localctx = AnalogParser.Arith_funcContext(self, self._ctx, self.state)
        self.enterRule(localctx, 28, self.RULE_arith_func)
        self._la = 0 # Token type
        try:
            self.enterOuterAlt(localctx, 1)
            self.state = 161
            _la = self._input.LA(1)
            if not(((((_la - 74)) & ~0x3f) == 0 and ((1 << (_la - 74)) & 262143) != 0)):
                self._errHandler.recoverInline(self)
            else:
                self._errHandler.reportMatch(self)
                self.consume()
        except RecognitionException as re:
            localctx.exception = re
            self._errHandler.reportError(self, re)
            self._errHandler.recover(self, re)
        finally:
            self.exitRule()
        return localctx


    class Math_funcContext(ParserRuleContext):
        __slots__ = 'parser'

        def __init__(self, parser, parent:ParserRuleContext=None, invokingState:int=-1):
            super().__init__(parent, invokingState)
            self.parser = parser

        def MIN(self):
            return self.getToken(AnalogParser.MIN, 0)

        def MAX(self):
            return self.getToken(AnalogParser.MAX, 0)

        def ABS(self):
            return self.getToken(AnalogParser.ABS, 0)

        def SIN(self):
            return self.getToken(AnalogParser.SIN, 0)

        def COS(self):
            return self.getToken(AnalogParser.COS, 0)

        def TAN(self):
            return self.getToken(AnalogParser.TAN, 0)

        def EXP(self):
            return self.getToken(AnalogParser.EXP, 0)

        def LOG(self):
            return self.getToken(AnalogParser.LOG, 0)

        def SINH(self):
            return self.getToken(AnalogParser.SINH, 0)

        def COSH(self):
            return self.getToken(AnalogParser.COSH, 0)

        def TANH(self):
            return self.getToken(AnalogParser.TANH, 0)

        def ATAN(self):
            return self.getToken(AnalogParser.ATAN, 0)

        def ACOS(self):
            return self.getToken(AnalogParser.ACOS, 0)

        def ASIN(self):
            return self.getToken(AnalogParser.ASIN, 0)

        def ATANH(self):
            return self.getToken(AnalogParser.ATANH, 0)

        def ASINH(self):
            return self.getToken(AnalogParser.ASINH, 0)

        def ACOSH(self):
            return self.getToken(AnalogParser.ACOSH, 0)

        def ATAN2(self):
            return self.getToken(AnalogParser.ATAN2, 0)

        def CONJ(self):
            return self.getToken(AnalogParser.CONJ, 0)

        def HEAVISIDE(self):
            return self.getToken(AnalogParser.HEAVISIDE, 0)

        def REAL(self):
            return self.getToken(AnalogParser.REAL, 0)

        def IMAG_FN(self):
            return self.getToken(AnalogParser.IMAG_FN, 0)

        def ROUND(self):
            return self.getToken(AnalogParser.ROUND, 0)

        def getRuleIndex(self):
            return AnalogParser.RULE_math_func

        def enterRule(self, listener:ParseTreeListener):
            if hasattr( listener, "enterMath_func" ):
                listener.enterMath_func(self)

        def exitRule(self, listener:ParseTreeListener):
            if hasattr( listener, "exitMath_func" ):
                listener.exitMath_func(self)

        def accept(self, visitor:ParseTreeVisitor):
            if hasattr( visitor, "visitMath_func" ):
                return visitor.visitMath_func(self)
            else:
                return visitor.visitChildren(self)




    def math_func(self):

        localctx = AnalogParser.Math_funcContext(self, self._ctx, self.state)
        self.enterRule(localctx, 30, self.RULE_math_func)
        self._la = 0 # Token type
        try:
            self.enterOuterAlt(localctx, 1)
            self.state = 163
            _la = self._input.LA(1)
            if not(((((_la - 48)) & ~0x3f) == 0 and ((1 << (_la - 48)) & 8388607) != 0)):
                self._errHandler.recoverInline(self)
            else:
                self._errHandler.reportMatch(self)
                self.consume()
        except RecognitionException as re:
            localctx.exception = re
            self._errHandler.reportError(self, re)
            self._errHandler.recover(self, re)
        finally:
            self.exitRule()
        return localctx


    class Quantum_funcContext(ParserRuleContext):
        __slots__ = 'parser'

        def __init__(self, parser, parent:ParserRuleContext=None, invokingState:int=-1):
            super().__init__(parent, invokingState)
            self.parser = parser

        def QUANTUMREGISTER(self):
            return self.getToken(AnalogParser.QUANTUMREGISTER, 0)

        def MODEREGISTER(self):
            return self.getToken(AnalogParser.MODEREGISTER, 0)

        def EVOLVE(self):
            return self.getToken(AnalogParser.EVOLVE, 0)

        def MEASURE(self):
            return self.getToken(AnalogParser.MEASURE, 0)

        def INITIALIZE(self):
            return self.getToken(AnalogParser.INITIALIZE, 0)

        def COMMUTATOR(self):
            return self.getToken(AnalogParser.COMMUTATOR, 0)

        def ANTICOMMUTATOR(self):
            return self.getToken(AnalogParser.ANTICOMMUTATOR, 0)

        def DAG(self):
            return self.getToken(AnalogParser.DAG, 0)

        def getRuleIndex(self):
            return AnalogParser.RULE_quantum_func

        def enterRule(self, listener:ParseTreeListener):
            if hasattr( listener, "enterQuantum_func" ):
                listener.enterQuantum_func(self)

        def exitRule(self, listener:ParseTreeListener):
            if hasattr( listener, "exitQuantum_func" ):
                listener.exitQuantum_func(self)

        def accept(self, visitor:ParseTreeVisitor):
            if hasattr( visitor, "visitQuantum_func" ):
                return visitor.visitQuantum_func(self)
            else:
                return visitor.visitChildren(self)




    def quantum_func(self):

        localctx = AnalogParser.Quantum_funcContext(self, self._ctx, self.state)
        self.enterRule(localctx, 32, self.RULE_quantum_func)
        self._la = 0 # Token type
        try:
            self.enterOuterAlt(localctx, 1)
            self.state = 165
            _la = self._input.LA(1)
            if not((((_la) & ~0x3f) == 0 and ((1 << _la) & 1573088) != 0) or ((((_la - 71)) & ~0x3f) == 0 and ((1 << (_la - 71)) & 7) != 0)):
                self._errHandler.recoverInline(self)
            else:
                self._errHandler.reportMatch(self)
                self.consume()
        except RecognitionException as re:
            localctx.exception = re
            self._errHandler.reportError(self, re)
            self._errHandler.recover(self, re)
        finally:
            self.exitRule()
        return localctx


    class List_funcContext(ParserRuleContext):
        __slots__ = 'parser'

        def __init__(self, parser, parent:ParserRuleContext=None, invokingState:int=-1):
            super().__init__(parent, invokingState)
            self.parser = parser

        def RANGE(self):
            return self.getToken(AnalogParser.RANGE, 0)

        def LENGTH(self):
            return self.getToken(AnalogParser.LENGTH, 0)

        def FLATTEN(self):
            return self.getToken(AnalogParser.FLATTEN, 0)

        def getRuleIndex(self):
            return AnalogParser.RULE_list_func

        def enterRule(self, listener:ParseTreeListener):
            if hasattr( listener, "enterList_func" ):
                listener.enterList_func(self)

        def exitRule(self, listener:ParseTreeListener):
            if hasattr( listener, "exitList_func" ):
                listener.exitList_func(self)

        def accept(self, visitor:ParseTreeVisitor):
            if hasattr( visitor, "visitList_func" ):
                return visitor.visitList_func(self)
            else:
                return visitor.visitChildren(self)




    def list_func(self):

        localctx = AnalogParser.List_funcContext(self, self._ctx, self.state)
        self.enterRule(localctx, 34, self.RULE_list_func)
        self._la = 0 # Token type
        try:
            self.enterOuterAlt(localctx, 1)
            self.state = 167
            _la = self._input.LA(1)
            if not(((((_la - 92)) & ~0x3f) == 0 and ((1 << (_la - 92)) & 13) != 0)):
                self._errHandler.recoverInline(self)
            else:
                self._errHandler.reportMatch(self)
                self.consume()
        except RecognitionException as re:
            localctx.exception = re
            self._errHandler.reportError(self, re)
            self._errHandler.recover(self, re)
        finally:
            self.exitRule()
        return localctx


    class Misc_funcContext(ParserRuleContext):
        __slots__ = 'parser'

        def __init__(self, parser, parent:ParserRuleContext=None, invokingState:int=-1):
            super().__init__(parent, invokingState)
            self.parser = parser

        def PRINT(self):
            return self.getToken(AnalogParser.PRINT, 0)

        def getRuleIndex(self):
            return AnalogParser.RULE_misc_func

        def enterRule(self, listener:ParseTreeListener):
            if hasattr( listener, "enterMisc_func" ):
                listener.enterMisc_func(self)

        def exitRule(self, listener:ParseTreeListener):
            if hasattr( listener, "exitMisc_func" ):
                listener.exitMisc_func(self)

        def accept(self, visitor:ParseTreeVisitor):
            if hasattr( visitor, "visitMisc_func" ):
                return visitor.visitMisc_func(self)
            else:
                return visitor.visitChildren(self)




    def misc_func(self):

        localctx = AnalogParser.Misc_funcContext(self, self._ctx, self.state)
        self.enterRule(localctx, 36, self.RULE_misc_func)
        try:
            self.enterOuterAlt(localctx, 1)
            self.state = 169
            self.match(AnalogParser.PRINT)
        except RecognitionException as re:
            localctx.exception = re
            self._errHandler.reportError(self, re)
            self._errHandler.recover(self, re)
        finally:
            self.exitRule()
        return localctx


    class Func_namesContext(ParserRuleContext):
        __slots__ = 'parser'

        def __init__(self, parser, parent:ParserRuleContext=None, invokingState:int=-1):
            super().__init__(parent, invokingState)
            self.parser = parser

        def math_func(self):
            return self.getTypedRuleContext(AnalogParser.Math_funcContext,0)


        def quantum_func(self):
            return self.getTypedRuleContext(AnalogParser.Quantum_funcContext,0)


        def list_func(self):
            return self.getTypedRuleContext(AnalogParser.List_funcContext,0)


        def misc_func(self):
            return self.getTypedRuleContext(AnalogParser.Misc_funcContext,0)


        def arith_func(self):
            return self.getTypedRuleContext(AnalogParser.Arith_funcContext,0)


        def getRuleIndex(self):
            return AnalogParser.RULE_func_names

        def enterRule(self, listener:ParseTreeListener):
            if hasattr( listener, "enterFunc_names" ):
                listener.enterFunc_names(self)

        def exitRule(self, listener:ParseTreeListener):
            if hasattr( listener, "exitFunc_names" ):
                listener.exitFunc_names(self)

        def accept(self, visitor:ParseTreeVisitor):
            if hasattr( visitor, "visitFunc_names" ):
                return visitor.visitFunc_names(self)
            else:
                return visitor.visitChildren(self)




    def func_names(self):

        localctx = AnalogParser.Func_namesContext(self, self._ctx, self.state)
        self.enterRule(localctx, 38, self.RULE_func_names)
        try:
            self.state = 176
            self._errHandler.sync(self)
            token = self._input.LA(1)
            if token in [48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70]:
                self.enterOuterAlt(localctx, 1)
                self.state = 171
                self.math_func()
                pass
            elif token in [5, 6, 7, 19, 20, 71, 72, 73]:
                self.enterOuterAlt(localctx, 2)
                self.state = 172
                self.quantum_func()
                pass
            elif token in [92, 94, 95]:
                self.enterOuterAlt(localctx, 3)
                self.state = 173
                self.list_func()
                pass
            elif token in [93]:
                self.enterOuterAlt(localctx, 4)
                self.state = 174
                self.misc_func()
                pass
            elif token in [74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91]:
                self.enterOuterAlt(localctx, 5)
                self.state = 175
                self.arith_func()
                pass
            else:
                raise NoViableAltException(self)

        except RecognitionException as re:
            localctx.exception = re
            self._errHandler.reportError(self, re)
            self._errHandler.recover(self, re)
        finally:
            self.exitRule()
        return localctx


    class ArgsContext(ParserRuleContext):
        __slots__ = 'parser'

        def __init__(self, parser, parent:ParserRuleContext=None, invokingState:int=-1):
            super().__init__(parent, invokingState)
            self.parser = parser

        def expr(self, i:int=None):
            if i is None:
                return self.getTypedRuleContexts(AnalogParser.ExprContext)
            else:
                return self.getTypedRuleContext(AnalogParser.ExprContext,i)


        def COMMA(self, i:int=None):
            if i is None:
                return self.getTokens(AnalogParser.COMMA)
            else:
                return self.getToken(AnalogParser.COMMA, i)

        def getRuleIndex(self):
            return AnalogParser.RULE_args

        def enterRule(self, listener:ParseTreeListener):
            if hasattr( listener, "enterArgs" ):
                listener.enterArgs(self)

        def exitRule(self, listener:ParseTreeListener):
            if hasattr( listener, "exitArgs" ):
                listener.exitArgs(self)

        def accept(self, visitor:ParseTreeVisitor):
            if hasattr( visitor, "visitArgs" ):
                return visitor.visitArgs(self)
            else:
                return visitor.visitChildren(self)




    def args(self):

        localctx = AnalogParser.ArgsContext(self, self._ctx, self.state)
        self.enterRule(localctx, 40, self.RULE_args)
        self._la = 0 # Token type
        try:
            self.enterOuterAlt(localctx, 1)
            self.state = 178
            self.expr()
            self.state = 183
            self._errHandler.sync(self)
            _alt = self._interp.adaptivePredict(self._input,13,self._ctx)
            while _alt!=2 and _alt!=ATN.INVALID_ALT_NUMBER:
                if _alt==1:
                    self.state = 179
                    self.match(AnalogParser.COMMA)
                    self.state = 180
                    self.expr() 
                self.state = 185
                self._errHandler.sync(self)
                _alt = self._interp.adaptivePredict(self._input,13,self._ctx)

            self.state = 187
            self._errHandler.sync(self)
            _la = self._input.LA(1)
            if _la==23:
                self.state = 186
                self.match(AnalogParser.COMMA)


        except RecognitionException as re:
            localctx.exception = re
            self._errHandler.reportError(self, re)
            self._errHandler.recover(self, re)
        finally:
            self.exitRule()
        return localctx


    class FuncContext(ParserRuleContext):
        __slots__ = 'parser'

        def __init__(self, parser, parent:ParserRuleContext=None, invokingState:int=-1):
            super().__init__(parent, invokingState)
            self.parser = parser

        def func_names(self):
            return self.getTypedRuleContext(AnalogParser.Func_namesContext,0)


        def LBRACKET(self):
            return self.getToken(AnalogParser.LBRACKET, 0)

        def RBRACKET(self):
            return self.getToken(AnalogParser.RBRACKET, 0)

        def args(self):
            return self.getTypedRuleContext(AnalogParser.ArgsContext,0)


        def getRuleIndex(self):
            return AnalogParser.RULE_func

        def enterRule(self, listener:ParseTreeListener):
            if hasattr( listener, "enterFunc" ):
                listener.enterFunc(self)

        def exitRule(self, listener:ParseTreeListener):
            if hasattr( listener, "exitFunc" ):
                listener.exitFunc(self)

        def accept(self, visitor:ParseTreeVisitor):
            if hasattr( visitor, "visitFunc" ):
                return visitor.visitFunc(self)
            else:
                return visitor.visitChildren(self)




    def func(self):

        localctx = AnalogParser.FuncContext(self, self._ctx, self.state)
        self.enterRule(localctx, 42, self.RULE_func)
        self._la = 0 # Token type
        try:
            self.enterOuterAlt(localctx, 1)
            self.state = 189
            self.func_names()
            self.state = 190
            self.match(AnalogParser.LBRACKET)
            self.state = 192
            self._errHandler.sync(self)
            _la = self._input.LA(1)
            if (((_la) & ~0x3f) == 0 and ((1 << _la) & -8783122202400) != 0) or ((((_la - 64)) & ~0x3f) == 0 and ((1 << (_la - 64)) & 1099511627775) != 0):
                self.state = 191
                self.args()


            self.state = 194
            self.match(AnalogParser.RBRACKET)
        except RecognitionException as re:
            localctx.exception = re
            self._errHandler.reportError(self, re)
            self._errHandler.recover(self, re)
        finally:
            self.exitRule()
        return localctx


    class Analog_listContext(ParserRuleContext):
        __slots__ = 'parser'

        def __init__(self, parser, parent:ParserRuleContext=None, invokingState:int=-1):
            super().__init__(parent, invokingState)
            self.parser = parser

        def SQUARELBRACKET(self):
            return self.getToken(AnalogParser.SQUARELBRACKET, 0)

        def SQUARERBRACKET(self):
            return self.getToken(AnalogParser.SQUARERBRACKET, 0)

        def expr(self, i:int=None):
            if i is None:
                return self.getTypedRuleContexts(AnalogParser.ExprContext)
            else:
                return self.getTypedRuleContext(AnalogParser.ExprContext,i)


        def COMMA(self, i:int=None):
            if i is None:
                return self.getTokens(AnalogParser.COMMA)
            else:
                return self.getToken(AnalogParser.COMMA, i)

        def getRuleIndex(self):
            return AnalogParser.RULE_analog_list

        def enterRule(self, listener:ParseTreeListener):
            if hasattr( listener, "enterAnalog_list" ):
                listener.enterAnalog_list(self)

        def exitRule(self, listener:ParseTreeListener):
            if hasattr( listener, "exitAnalog_list" ):
                listener.exitAnalog_list(self)

        def accept(self, visitor:ParseTreeVisitor):
            if hasattr( visitor, "visitAnalog_list" ):
                return visitor.visitAnalog_list(self)
            else:
                return visitor.visitChildren(self)




    def analog_list(self):

        localctx = AnalogParser.Analog_listContext(self, self._ctx, self.state)
        self.enterRule(localctx, 44, self.RULE_analog_list)
        self._la = 0 # Token type
        try:
            self.enterOuterAlt(localctx, 1)
            self.state = 196
            self.match(AnalogParser.SQUARELBRACKET)
            self.state = 198
            self._errHandler.sync(self)
            _la = self._input.LA(1)
            if (((_la) & ~0x3f) == 0 and ((1 << _la) & -8783122202400) != 0) or ((((_la - 64)) & ~0x3f) == 0 and ((1 << (_la - 64)) & 1099511627775) != 0):
                self.state = 197
                self.expr()


            self.state = 204
            self._errHandler.sync(self)
            _alt = self._interp.adaptivePredict(self._input,17,self._ctx)
            while _alt!=2 and _alt!=ATN.INVALID_ALT_NUMBER:
                if _alt==1:
                    self.state = 200
                    self.match(AnalogParser.COMMA)
                    self.state = 201
                    self.expr() 
                self.state = 206
                self._errHandler.sync(self)
                _alt = self._interp.adaptivePredict(self._input,17,self._ctx)

            self.state = 208
            self._errHandler.sync(self)
            _la = self._input.LA(1)
            if _la==23:
                self.state = 207
                self.match(AnalogParser.COMMA)


            self.state = 210
            self.match(AnalogParser.SQUARERBRACKET)
        except RecognitionException as re:
            localctx.exception = re
            self._errHandler.reportError(self, re)
            self._errHandler.recover(self, re)
        finally:
            self.exitRule()
        return localctx


    class IexprContext(ParserRuleContext):
        __slots__ = 'parser'

        def __init__(self, parser, parent:ParserRuleContext=None, invokingState:int=-1):
            super().__init__(parent, invokingState)
            self.parser = parser

        def terminal(self):
            return self.getTypedRuleContext(AnalogParser.TerminalContext,0)


        def iexpr(self):
            return self.getTypedRuleContext(AnalogParser.IexprContext,0)


        def SQUARELBRACKET(self):
            return self.getToken(AnalogParser.SQUARELBRACKET, 0)

        def expr(self):
            return self.getTypedRuleContext(AnalogParser.ExprContext,0)


        def SQUARERBRACKET(self):
            return self.getToken(AnalogParser.SQUARERBRACKET, 0)

        def getRuleIndex(self):
            return AnalogParser.RULE_iexpr

        def enterRule(self, listener:ParseTreeListener):
            if hasattr( listener, "enterIexpr" ):
                listener.enterIexpr(self)

        def exitRule(self, listener:ParseTreeListener):
            if hasattr( listener, "exitIexpr" ):
                listener.exitIexpr(self)

        def accept(self, visitor:ParseTreeVisitor):
            if hasattr( visitor, "visitIexpr" ):
                return visitor.visitIexpr(self)
            else:
                return visitor.visitChildren(self)



    def iexpr(self, _p:int=0):
        _parentctx = self._ctx
        _parentState = self.state
        localctx = AnalogParser.IexprContext(self, self._ctx, _parentState)
        _prevctx = localctx
        _startState = 46
        self.enterRecursionRule(localctx, 46, self.RULE_iexpr, _p)
        try:
            self.enterOuterAlt(localctx, 1)
            self.state = 213
            self.terminal()
            self._ctx.stop = self._input.LT(-1)
            self.state = 222
            self._errHandler.sync(self)
            _alt = self._interp.adaptivePredict(self._input,19,self._ctx)
            while _alt!=2 and _alt!=ATN.INVALID_ALT_NUMBER:
                if _alt==1:
                    if self._parseListeners is not None:
                        self.triggerExitRuleEvent()
                    _prevctx = localctx
                    localctx = AnalogParser.IexprContext(self, _parentctx, _parentState)
                    self.pushNewRecursionContext(localctx, _startState, self.RULE_iexpr)
                    self.state = 215
                    if not self.precpred(self._ctx, 1):
                        from antlr4.error.Errors import FailedPredicateException
                        raise FailedPredicateException(self, "self.precpred(self._ctx, 1)")
                    self.state = 216
                    self.match(AnalogParser.SQUARELBRACKET)
                    self.state = 217
                    self.expr()
                    self.state = 218
                    self.match(AnalogParser.SQUARERBRACKET) 
                self.state = 224
                self._errHandler.sync(self)
                _alt = self._interp.adaptivePredict(self._input,19,self._ctx)

        except RecognitionException as re:
            localctx.exception = re
            self._errHandler.reportError(self, re)
            self._errHandler.recover(self, re)
        finally:
            self.unrollRecursionContexts(_parentctx)
        return localctx


    class ComplexContext(ParserRuleContext):
        __slots__ = 'parser'

        def __init__(self, parser, parent:ParserRuleContext=None, invokingState:int=-1):
            super().__init__(parent, invokingState)
            self.parser = parser

        def REAL_PART(self):
            return self.getToken(AnalogParser.REAL_PART, 0)

        def IMAG_PART(self):
            return self.getToken(AnalogParser.IMAG_PART, 0)

        def getRuleIndex(self):
            return AnalogParser.RULE_complex

        def enterRule(self, listener:ParseTreeListener):
            if hasattr( listener, "enterComplex" ):
                listener.enterComplex(self)

        def exitRule(self, listener:ParseTreeListener):
            if hasattr( listener, "exitComplex" ):
                listener.exitComplex(self)

        def accept(self, visitor:ParseTreeVisitor):
            if hasattr( visitor, "visitComplex" ):
                return visitor.visitComplex(self)
            else:
                return visitor.visitChildren(self)




    def complex_(self):

        localctx = AnalogParser.ComplexContext(self, self._ctx, self.state)
        self.enterRule(localctx, 48, self.RULE_complex)
        self._la = 0 # Token type
        try:
            self.state = 230
            self._errHandler.sync(self)
            la_ = self._interp.adaptivePredict(self._input,21,self._ctx)
            if la_ == 1:
                self.enterOuterAlt(localctx, 1)
                self.state = 225
                self.match(AnalogParser.REAL_PART)
                pass

            elif la_ == 2:
                self.enterOuterAlt(localctx, 2)
                self.state = 227
                self._errHandler.sync(self)
                _la = self._input.LA(1)
                if _la==46:
                    self.state = 226
                    self.match(AnalogParser.REAL_PART)


                self.state = 229
                self.match(AnalogParser.IMAG_PART)
                pass


        except RecognitionException as re:
            localctx.exception = re
            self._errHandler.reportError(self, re)
            self._errHandler.recover(self, re)
        finally:
            self.exitRule()
        return localctx


    class Math_terminalContext(ParserRuleContext):
        __slots__ = 'parser'

        def __init__(self, parser, parent:ParserRuleContext=None, invokingState:int=-1):
            super().__init__(parent, invokingState)
            self.parser = parser

        def INT(self):
            return self.getToken(AnalogParser.INT, 0)

        def FLOAT(self):
            return self.getToken(AnalogParser.FLOAT, 0)

        def MATH_VAR(self):
            return self.getToken(AnalogParser.MATH_VAR, 0)

        def complex_(self):
            return self.getTypedRuleContext(AnalogParser.ComplexContext,0)


        def access(self):
            return self.getTypedRuleContext(AnalogParser.AccessContext,0)


        def pexpr(self):
            return self.getTypedRuleContext(AnalogParser.PexprContext,0)


        def getRuleIndex(self):
            return AnalogParser.RULE_math_terminal

        def enterRule(self, listener:ParseTreeListener):
            if hasattr( listener, "enterMath_terminal" ):
                listener.enterMath_terminal(self)

        def exitRule(self, listener:ParseTreeListener):
            if hasattr( listener, "exitMath_terminal" ):
                listener.exitMath_terminal(self)

        def accept(self, visitor:ParseTreeVisitor):
            if hasattr( visitor, "visitMath_terminal" ):
                return visitor.visitMath_terminal(self)
            else:
                return visitor.visitChildren(self)




    def math_terminal(self):

        localctx = AnalogParser.Math_terminalContext(self, self._ctx, self.state)
        self.enterRule(localctx, 50, self.RULE_math_terminal)
        try:
            self.state = 238
            self._errHandler.sync(self)
            token = self._input.LA(1)
            if token in [43]:
                self.enterOuterAlt(localctx, 1)
                self.state = 232
                self.match(AnalogParser.INT)
                pass
            elif token in [44]:
                self.enterOuterAlt(localctx, 2)
                self.state = 233
                self.match(AnalogParser.FLOAT)
                pass
            elif token in [45]:
                self.enterOuterAlt(localctx, 3)
                self.state = 234
                self.match(AnalogParser.MATH_VAR)
                pass
            elif token in [46, 47]:
                self.enterOuterAlt(localctx, 4)
                self.state = 235
                self.complex_()
                pass
            elif token in [103]:
                self.enterOuterAlt(localctx, 5)
                self.state = 236
                self.access()
                pass
            elif token in [24]:
                self.enterOuterAlt(localctx, 6)
                self.state = 237
                self.pexpr()
                pass
            else:
                raise NoViableAltException(self)

        except RecognitionException as re:
            localctx.exception = re
            self._errHandler.reportError(self, re)
            self._errHandler.recover(self, re)
        finally:
            self.exitRule()
        return localctx


    class PexprContext(ParserRuleContext):
        __slots__ = 'parser'

        def __init__(self, parser, parent:ParserRuleContext=None, invokingState:int=-1):
            super().__init__(parent, invokingState)
            self.parser = parser

        def LBRACKET(self):
            return self.getToken(AnalogParser.LBRACKET, 0)

        def expr(self):
            return self.getTypedRuleContext(AnalogParser.ExprContext,0)


        def RBRACKET(self):
            return self.getToken(AnalogParser.RBRACKET, 0)

        def getRuleIndex(self):
            return AnalogParser.RULE_pexpr

        def enterRule(self, listener:ParseTreeListener):
            if hasattr( listener, "enterPexpr" ):
                listener.enterPexpr(self)

        def exitRule(self, listener:ParseTreeListener):
            if hasattr( listener, "exitPexpr" ):
                listener.exitPexpr(self)

        def accept(self, visitor:ParseTreeVisitor):
            if hasattr( visitor, "visitPexpr" ):
                return visitor.visitPexpr(self)
            else:
                return visitor.visitChildren(self)




    def pexpr(self):

        localctx = AnalogParser.PexprContext(self, self._ctx, self.state)
        self.enterRule(localctx, 52, self.RULE_pexpr)
        try:
            self.enterOuterAlt(localctx, 1)
            self.state = 240
            self.match(AnalogParser.LBRACKET)
            self.state = 241
            self.expr()
            self.state = 242
            self.match(AnalogParser.RBRACKET)
        except RecognitionException as re:
            localctx.exception = re
            self._errHandler.reportError(self, re)
            self._errHandler.recover(self, re)
        finally:
            self.exitRule()
        return localctx


    class EexprContext(ParserRuleContext):
        __slots__ = 'parser'

        def __init__(self, parser, parent:ParserRuleContext=None, invokingState:int=-1):
            super().__init__(parent, invokingState)
            self.parser = parser

        def iexpr(self):
            return self.getTypedRuleContext(AnalogParser.IexprContext,0)


        def POWER(self):
            return self.getToken(AnalogParser.POWER, 0)

        def uexpr(self):
            return self.getTypedRuleContext(AnalogParser.UexprContext,0)


        def getRuleIndex(self):
            return AnalogParser.RULE_eexpr

        def enterRule(self, listener:ParseTreeListener):
            if hasattr( listener, "enterEexpr" ):
                listener.enterEexpr(self)

        def exitRule(self, listener:ParseTreeListener):
            if hasattr( listener, "exitEexpr" ):
                listener.exitEexpr(self)

        def accept(self, visitor:ParseTreeVisitor):
            if hasattr( visitor, "visitEexpr" ):
                return visitor.visitEexpr(self)
            else:
                return visitor.visitChildren(self)




    def eexpr(self):

        localctx = AnalogParser.EexprContext(self, self._ctx, self.state)
        self.enterRule(localctx, 54, self.RULE_eexpr)
        try:
            self.state = 249
            self._errHandler.sync(self)
            la_ = self._interp.adaptivePredict(self._input,23,self._ctx)
            if la_ == 1:
                self.enterOuterAlt(localctx, 1)
                self.state = 244
                self.iexpr(0)
                pass

            elif la_ == 2:
                self.enterOuterAlt(localctx, 2)
                self.state = 245
                self.iexpr(0)
                self.state = 246
                self.match(AnalogParser.POWER)
                self.state = 247
                self.uexpr()
                pass


        except RecognitionException as re:
            localctx.exception = re
            self._errHandler.reportError(self, re)
            self._errHandler.recover(self, re)
        finally:
            self.exitRule()
        return localctx


    class UexprContext(ParserRuleContext):
        __slots__ = 'parser'

        def __init__(self, parser, parent:ParserRuleContext=None, invokingState:int=-1):
            super().__init__(parent, invokingState)
            self.parser = parser

        def eexpr(self):
            return self.getTypedRuleContext(AnalogParser.EexprContext,0)


        def uexpr(self):
            return self.getTypedRuleContext(AnalogParser.UexprContext,0)


        def PLUS(self):
            return self.getToken(AnalogParser.PLUS, 0)

        def MINUS(self):
            return self.getToken(AnalogParser.MINUS, 0)

        def NOT(self):
            return self.getToken(AnalogParser.NOT, 0)

        def getRuleIndex(self):
            return AnalogParser.RULE_uexpr

        def enterRule(self, listener:ParseTreeListener):
            if hasattr( listener, "enterUexpr" ):
                listener.enterUexpr(self)

        def exitRule(self, listener:ParseTreeListener):
            if hasattr( listener, "exitUexpr" ):
                listener.exitUexpr(self)

        def accept(self, visitor:ParseTreeVisitor):
            if hasattr( visitor, "visitUexpr" ):
                return visitor.visitUexpr(self)
            else:
                return visitor.visitChildren(self)




    def uexpr(self):

        localctx = AnalogParser.UexprContext(self, self._ctx, self.state)
        self.enterRule(localctx, 56, self.RULE_uexpr)
        self._la = 0 # Token type
        try:
            self.state = 254
            self._errHandler.sync(self)
            token = self._input.LA(1)
            if token in [5, 6, 7, 17, 18, 19, 20, 24, 26, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103]:
                self.enterOuterAlt(localctx, 1)
                self.state = 251
                self.eexpr()
                pass
            elif token in [16, 32, 33]:
                self.enterOuterAlt(localctx, 2)
                self.state = 252
                _la = self._input.LA(1)
                if not((((_la) & ~0x3f) == 0 and ((1 << _la) & 12884967424) != 0)):
                    self._errHandler.recoverInline(self)
                else:
                    self._errHandler.reportMatch(self)
                    self.consume()
                self.state = 253
                self.uexpr()
                pass
            else:
                raise NoViableAltException(self)

        except RecognitionException as re:
            localctx.exception = re
            self._errHandler.reportError(self, re)
            self._errHandler.recover(self, re)
        finally:
            self.exitRule()
        return localctx


    class MexprContext(ParserRuleContext):
        __slots__ = 'parser'

        def __init__(self, parser, parent:ParserRuleContext=None, invokingState:int=-1):
            super().__init__(parent, invokingState)
            self.parser = parser

        def uexpr(self, i:int=None):
            if i is None:
                return self.getTypedRuleContexts(AnalogParser.UexprContext)
            else:
                return self.getTypedRuleContext(AnalogParser.UexprContext,i)


        def mexpr(self):
            return self.getTypedRuleContext(AnalogParser.MexprContext,0)


        def MULT(self, i:int=None):
            if i is None:
                return self.getTokens(AnalogParser.MULT)
            else:
                return self.getToken(AnalogParser.MULT, i)

        def DIV(self, i:int=None):
            if i is None:
                return self.getTokens(AnalogParser.DIV)
            else:
                return self.getToken(AnalogParser.DIV, i)

        def AT(self, i:int=None):
            if i is None:
                return self.getTokens(AnalogParser.AT)
            else:
                return self.getToken(AnalogParser.AT, i)

        def getRuleIndex(self):
            return AnalogParser.RULE_mexpr

        def enterRule(self, listener:ParseTreeListener):
            if hasattr( listener, "enterMexpr" ):
                listener.enterMexpr(self)

        def exitRule(self, listener:ParseTreeListener):
            if hasattr( listener, "exitMexpr" ):
                listener.exitMexpr(self)

        def accept(self, visitor:ParseTreeVisitor):
            if hasattr( visitor, "visitMexpr" ):
                return visitor.visitMexpr(self)
            else:
                return visitor.visitChildren(self)



    def mexpr(self, _p:int=0):
        _parentctx = self._ctx
        _parentState = self.state
        localctx = AnalogParser.MexprContext(self, self._ctx, _parentState)
        _prevctx = localctx
        _startState = 58
        self.enterRecursionRule(localctx, 58, self.RULE_mexpr, _p)
        try:
            self.enterOuterAlt(localctx, 1)
            self.state = 257
            self.uexpr()
            self._ctx.stop = self._input.LT(-1)
            self.state = 282
            self._errHandler.sync(self)
            _alt = self._interp.adaptivePredict(self._input,29,self._ctx)
            while _alt!=2 and _alt!=ATN.INVALID_ALT_NUMBER:
                if _alt==1:
                    if self._parseListeners is not None:
                        self.triggerExitRuleEvent()
                    _prevctx = localctx
                    self.state = 280
                    self._errHandler.sync(self)
                    la_ = self._interp.adaptivePredict(self._input,28,self._ctx)
                    if la_ == 1:
                        localctx = AnalogParser.MexprContext(self, _parentctx, _parentState)
                        self.pushNewRecursionContext(localctx, _startState, self.RULE_mexpr)
                        self.state = 259
                        if not self.precpred(self._ctx, 3):
                            from antlr4.error.Errors import FailedPredicateException
                            raise FailedPredicateException(self, "self.precpred(self._ctx, 3)")
                        self.state = 262 
                        self._errHandler.sync(self)
                        _alt = 1
                        while _alt!=2 and _alt!=ATN.INVALID_ALT_NUMBER:
                            if _alt == 1:
                                self.state = 260
                                self.match(AnalogParser.MULT)
                                self.state = 261
                                self.uexpr()

                            else:
                                raise NoViableAltException(self)
                            self.state = 264 
                            self._errHandler.sync(self)
                            _alt = self._interp.adaptivePredict(self._input,25,self._ctx)

                        pass

                    elif la_ == 2:
                        localctx = AnalogParser.MexprContext(self, _parentctx, _parentState)
                        self.pushNewRecursionContext(localctx, _startState, self.RULE_mexpr)
                        self.state = 266
                        if not self.precpred(self._ctx, 2):
                            from antlr4.error.Errors import FailedPredicateException
                            raise FailedPredicateException(self, "self.precpred(self._ctx, 2)")
                        self.state = 269 
                        self._errHandler.sync(self)
                        _alt = 1
                        while _alt!=2 and _alt!=ATN.INVALID_ALT_NUMBER:
                            if _alt == 1:
                                self.state = 267
                                self.match(AnalogParser.DIV)
                                self.state = 268
                                self.uexpr()

                            else:
                                raise NoViableAltException(self)
                            self.state = 271 
                            self._errHandler.sync(self)
                            _alt = self._interp.adaptivePredict(self._input,26,self._ctx)

                        pass

                    elif la_ == 3:
                        localctx = AnalogParser.MexprContext(self, _parentctx, _parentState)
                        self.pushNewRecursionContext(localctx, _startState, self.RULE_mexpr)
                        self.state = 273
                        if not self.precpred(self._ctx, 1):
                            from antlr4.error.Errors import FailedPredicateException
                            raise FailedPredicateException(self, "self.precpred(self._ctx, 1)")
                        self.state = 276 
                        self._errHandler.sync(self)
                        _alt = 1
                        while _alt!=2 and _alt!=ATN.INVALID_ALT_NUMBER:
                            if _alt == 1:
                                self.state = 274
                                self.match(AnalogParser.AT)
                                self.state = 275
                                self.uexpr()

                            else:
                                raise NoViableAltException(self)
                            self.state = 278 
                            self._errHandler.sync(self)
                            _alt = self._interp.adaptivePredict(self._input,27,self._ctx)

                        pass

             
                self.state = 284
                self._errHandler.sync(self)
                _alt = self._interp.adaptivePredict(self._input,29,self._ctx)

        except RecognitionException as re:
            localctx.exception = re
            self._errHandler.reportError(self, re)
            self._errHandler.recover(self, re)
        finally:
            self.unrollRecursionContexts(_parentctx)
        return localctx


    class AexprContext(ParserRuleContext):
        __slots__ = 'parser'

        def __init__(self, parser, parent:ParserRuleContext=None, invokingState:int=-1):
            super().__init__(parent, invokingState)
            self.parser = parser

        def mexpr(self, i:int=None):
            if i is None:
                return self.getTypedRuleContexts(AnalogParser.MexprContext)
            else:
                return self.getTypedRuleContext(AnalogParser.MexprContext,i)


        def aexpr(self):
            return self.getTypedRuleContext(AnalogParser.AexprContext,0)


        def PLUS(self, i:int=None):
            if i is None:
                return self.getTokens(AnalogParser.PLUS)
            else:
                return self.getToken(AnalogParser.PLUS, i)

        def MINUS(self, i:int=None):
            if i is None:
                return self.getTokens(AnalogParser.MINUS)
            else:
                return self.getToken(AnalogParser.MINUS, i)

        def getRuleIndex(self):
            return AnalogParser.RULE_aexpr

        def enterRule(self, listener:ParseTreeListener):
            if hasattr( listener, "enterAexpr" ):
                listener.enterAexpr(self)

        def exitRule(self, listener:ParseTreeListener):
            if hasattr( listener, "exitAexpr" ):
                listener.exitAexpr(self)

        def accept(self, visitor:ParseTreeVisitor):
            if hasattr( visitor, "visitAexpr" ):
                return visitor.visitAexpr(self)
            else:
                return visitor.visitChildren(self)



    def aexpr(self, _p:int=0):
        _parentctx = self._ctx
        _parentState = self.state
        localctx = AnalogParser.AexprContext(self, self._ctx, _parentState)
        _prevctx = localctx
        _startState = 60
        self.enterRecursionRule(localctx, 60, self.RULE_aexpr, _p)
        try:
            self.enterOuterAlt(localctx, 1)
            self.state = 286
            self.mexpr(0)
            self._ctx.stop = self._input.LT(-1)
            self.state = 304
            self._errHandler.sync(self)
            _alt = self._interp.adaptivePredict(self._input,33,self._ctx)
            while _alt!=2 and _alt!=ATN.INVALID_ALT_NUMBER:
                if _alt==1:
                    if self._parseListeners is not None:
                        self.triggerExitRuleEvent()
                    _prevctx = localctx
                    self.state = 302
                    self._errHandler.sync(self)
                    la_ = self._interp.adaptivePredict(self._input,32,self._ctx)
                    if la_ == 1:
                        localctx = AnalogParser.AexprContext(self, _parentctx, _parentState)
                        self.pushNewRecursionContext(localctx, _startState, self.RULE_aexpr)
                        self.state = 288
                        if not self.precpred(self._ctx, 2):
                            from antlr4.error.Errors import FailedPredicateException
                            raise FailedPredicateException(self, "self.precpred(self._ctx, 2)")
                        self.state = 291 
                        self._errHandler.sync(self)
                        _alt = 1
                        while _alt!=2 and _alt!=ATN.INVALID_ALT_NUMBER:
                            if _alt == 1:
                                self.state = 289
                                self.match(AnalogParser.PLUS)
                                self.state = 290
                                self.mexpr(0)

                            else:
                                raise NoViableAltException(self)
                            self.state = 293 
                            self._errHandler.sync(self)
                            _alt = self._interp.adaptivePredict(self._input,30,self._ctx)

                        pass

                    elif la_ == 2:
                        localctx = AnalogParser.AexprContext(self, _parentctx, _parentState)
                        self.pushNewRecursionContext(localctx, _startState, self.RULE_aexpr)
                        self.state = 295
                        if not self.precpred(self._ctx, 1):
                            from antlr4.error.Errors import FailedPredicateException
                            raise FailedPredicateException(self, "self.precpred(self._ctx, 1)")
                        self.state = 298 
                        self._errHandler.sync(self)
                        _alt = 1
                        while _alt!=2 and _alt!=ATN.INVALID_ALT_NUMBER:
                            if _alt == 1:
                                self.state = 296
                                self.match(AnalogParser.MINUS)
                                self.state = 297
                                self.mexpr(0)

                            else:
                                raise NoViableAltException(self)
                            self.state = 300 
                            self._errHandler.sync(self)
                            _alt = self._interp.adaptivePredict(self._input,31,self._ctx)

                        pass

             
                self.state = 306
                self._errHandler.sync(self)
                _alt = self._interp.adaptivePredict(self._input,33,self._ctx)

        except RecognitionException as re:
            localctx.exception = re
            self._errHandler.reportError(self, re)
            self._errHandler.recover(self, re)
        finally:
            self.unrollRecursionContexts(_parentctx)
        return localctx


    class CexprContext(ParserRuleContext):
        __slots__ = 'parser'

        def __init__(self, parser, parent:ParserRuleContext=None, invokingState:int=-1):
            super().__init__(parent, invokingState)
            self.parser = parser

        def aexpr(self):
            return self.getTypedRuleContext(AnalogParser.AexprContext,0)


        def cexpr(self):
            return self.getTypedRuleContext(AnalogParser.CexprContext,0)


        def LT(self):
            return self.getToken(AnalogParser.LT, 0)

        def LEQ(self):
            return self.getToken(AnalogParser.LEQ, 0)

        def GT(self):
            return self.getToken(AnalogParser.GT, 0)

        def GEQ(self):
            return self.getToken(AnalogParser.GEQ, 0)

        def getRuleIndex(self):
            return AnalogParser.RULE_cexpr

        def enterRule(self, listener:ParseTreeListener):
            if hasattr( listener, "enterCexpr" ):
                listener.enterCexpr(self)

        def exitRule(self, listener:ParseTreeListener):
            if hasattr( listener, "exitCexpr" ):
                listener.exitCexpr(self)

        def accept(self, visitor:ParseTreeVisitor):
            if hasattr( visitor, "visitCexpr" ):
                return visitor.visitCexpr(self)
            else:
                return visitor.visitChildren(self)



    def cexpr(self, _p:int=0):
        _parentctx = self._ctx
        _parentState = self.state
        localctx = AnalogParser.CexprContext(self, self._ctx, _parentState)
        _prevctx = localctx
        _startState = 62
        self.enterRecursionRule(localctx, 62, self.RULE_cexpr, _p)
        self._la = 0 # Token type
        try:
            self.enterOuterAlt(localctx, 1)
            self.state = 308
            self.aexpr(0)
            self._ctx.stop = self._input.LT(-1)
            self.state = 315
            self._errHandler.sync(self)
            _alt = self._interp.adaptivePredict(self._input,34,self._ctx)
            while _alt!=2 and _alt!=ATN.INVALID_ALT_NUMBER:
                if _alt==1:
                    if self._parseListeners is not None:
                        self.triggerExitRuleEvent()
                    _prevctx = localctx
                    localctx = AnalogParser.CexprContext(self, _parentctx, _parentState)
                    self.pushNewRecursionContext(localctx, _startState, self.RULE_cexpr)
                    self.state = 310
                    if not self.precpred(self._ctx, 1):
                        from antlr4.error.Errors import FailedPredicateException
                        raise FailedPredicateException(self, "self.precpred(self._ctx, 1)")
                    self.state = 311
                    _la = self._input.LA(1)
                    if not((((_la) & ~0x3f) == 0 and ((1 << _la) & 4123168604160) != 0)):
                        self._errHandler.recoverInline(self)
                    else:
                        self._errHandler.reportMatch(self)
                        self.consume()
                    self.state = 312
                    self.aexpr(0) 
                self.state = 317
                self._errHandler.sync(self)
                _alt = self._interp.adaptivePredict(self._input,34,self._ctx)

        except RecognitionException as re:
            localctx.exception = re
            self._errHandler.reportError(self, re)
            self._errHandler.recover(self, re)
        finally:
            self.unrollRecursionContexts(_parentctx)
        return localctx


    class EqexprContext(ParserRuleContext):
        __slots__ = 'parser'

        def __init__(self, parser, parent:ParserRuleContext=None, invokingState:int=-1):
            super().__init__(parent, invokingState)
            self.parser = parser

        def cexpr(self):
            return self.getTypedRuleContext(AnalogParser.CexprContext,0)


        def eqexpr(self):
            return self.getTypedRuleContext(AnalogParser.EqexprContext,0)


        def EQ(self):
            return self.getToken(AnalogParser.EQ, 0)

        def NEQ(self):
            return self.getToken(AnalogParser.NEQ, 0)

        def getRuleIndex(self):
            return AnalogParser.RULE_eqexpr

        def enterRule(self, listener:ParseTreeListener):
            if hasattr( listener, "enterEqexpr" ):
                listener.enterEqexpr(self)

        def exitRule(self, listener:ParseTreeListener):
            if hasattr( listener, "exitEqexpr" ):
                listener.exitEqexpr(self)

        def accept(self, visitor:ParseTreeVisitor):
            if hasattr( visitor, "visitEqexpr" ):
                return visitor.visitEqexpr(self)
            else:
                return visitor.visitChildren(self)



    def eqexpr(self, _p:int=0):
        _parentctx = self._ctx
        _parentState = self.state
        localctx = AnalogParser.EqexprContext(self, self._ctx, _parentState)
        _prevctx = localctx
        _startState = 64
        self.enterRecursionRule(localctx, 64, self.RULE_eqexpr, _p)
        self._la = 0 # Token type
        try:
            self.enterOuterAlt(localctx, 1)
            self.state = 319
            self.cexpr(0)
            self._ctx.stop = self._input.LT(-1)
            self.state = 326
            self._errHandler.sync(self)
            _alt = self._interp.adaptivePredict(self._input,35,self._ctx)
            while _alt!=2 and _alt!=ATN.INVALID_ALT_NUMBER:
                if _alt==1:
                    if self._parseListeners is not None:
                        self.triggerExitRuleEvent()
                    _prevctx = localctx
                    localctx = AnalogParser.EqexprContext(self, _parentctx, _parentState)
                    self.pushNewRecursionContext(localctx, _startState, self.RULE_eqexpr)
                    self.state = 321
                    if not self.precpred(self._ctx, 1):
                        from antlr4.error.Errors import FailedPredicateException
                        raise FailedPredicateException(self, "self.precpred(self._ctx, 1)")
                    self.state = 322
                    _la = self._input.LA(1)
                    if not(_la==36 or _la==37):
                        self._errHandler.recoverInline(self)
                    else:
                        self._errHandler.reportMatch(self)
                        self.consume()
                    self.state = 323
                    self.cexpr(0) 
                self.state = 328
                self._errHandler.sync(self)
                _alt = self._interp.adaptivePredict(self._input,35,self._ctx)

        except RecognitionException as re:
            localctx.exception = re
            self._errHandler.reportError(self, re)
            self._errHandler.recover(self, re)
        finally:
            self.unrollRecursionContexts(_parentctx)
        return localctx


    class AndexprContext(ParserRuleContext):
        __slots__ = 'parser'

        def __init__(self, parser, parent:ParserRuleContext=None, invokingState:int=-1):
            super().__init__(parent, invokingState)
            self.parser = parser

        def eqexpr(self, i:int=None):
            if i is None:
                return self.getTypedRuleContexts(AnalogParser.EqexprContext)
            else:
                return self.getTypedRuleContext(AnalogParser.EqexprContext,i)


        def AND(self, i:int=None):
            if i is None:
                return self.getTokens(AnalogParser.AND)
            else:
                return self.getToken(AnalogParser.AND, i)

        def getRuleIndex(self):
            return AnalogParser.RULE_andexpr

        def enterRule(self, listener:ParseTreeListener):
            if hasattr( listener, "enterAndexpr" ):
                listener.enterAndexpr(self)

        def exitRule(self, listener:ParseTreeListener):
            if hasattr( listener, "exitAndexpr" ):
                listener.exitAndexpr(self)

        def accept(self, visitor:ParseTreeVisitor):
            if hasattr( visitor, "visitAndexpr" ):
                return visitor.visitAndexpr(self)
            else:
                return visitor.visitChildren(self)




    def andexpr(self):

        localctx = AnalogParser.AndexprContext(self, self._ctx, self.state)
        self.enterRule(localctx, 66, self.RULE_andexpr)
        self._la = 0 # Token type
        try:
            self.state = 337
            self._errHandler.sync(self)
            la_ = self._interp.adaptivePredict(self._input,37,self._ctx)
            if la_ == 1:
                self.enterOuterAlt(localctx, 1)
                self.state = 329
                self.eqexpr(0)
                pass

            elif la_ == 2:
                self.enterOuterAlt(localctx, 2)
                self.state = 330
                self.eqexpr(0)
                self.state = 333 
                self._errHandler.sync(self)
                _la = self._input.LA(1)
                while True:
                    self.state = 331
                    self.match(AnalogParser.AND)
                    self.state = 332
                    self.eqexpr(0)
                    self.state = 335 
                    self._errHandler.sync(self)
                    _la = self._input.LA(1)
                    if not (_la==13):
                        break

                pass


        except RecognitionException as re:
            localctx.exception = re
            self._errHandler.reportError(self, re)
            self._errHandler.recover(self, re)
        finally:
            self.exitRule()
        return localctx


    class XorexprContext(ParserRuleContext):
        __slots__ = 'parser'

        def __init__(self, parser, parent:ParserRuleContext=None, invokingState:int=-1):
            super().__init__(parent, invokingState)
            self.parser = parser

        def andexpr(self, i:int=None):
            if i is None:
                return self.getTypedRuleContexts(AnalogParser.AndexprContext)
            else:
                return self.getTypedRuleContext(AnalogParser.AndexprContext,i)


        def XOR(self, i:int=None):
            if i is None:
                return self.getTokens(AnalogParser.XOR)
            else:
                return self.getToken(AnalogParser.XOR, i)

        def getRuleIndex(self):
            return AnalogParser.RULE_xorexpr

        def enterRule(self, listener:ParseTreeListener):
            if hasattr( listener, "enterXorexpr" ):
                listener.enterXorexpr(self)

        def exitRule(self, listener:ParseTreeListener):
            if hasattr( listener, "exitXorexpr" ):
                listener.exitXorexpr(self)

        def accept(self, visitor:ParseTreeVisitor):
            if hasattr( visitor, "visitXorexpr" ):
                return visitor.visitXorexpr(self)
            else:
                return visitor.visitChildren(self)




    def xorexpr(self):

        localctx = AnalogParser.XorexprContext(self, self._ctx, self.state)
        self.enterRule(localctx, 68, self.RULE_xorexpr)
        self._la = 0 # Token type
        try:
            self.state = 347
            self._errHandler.sync(self)
            la_ = self._interp.adaptivePredict(self._input,39,self._ctx)
            if la_ == 1:
                self.enterOuterAlt(localctx, 1)
                self.state = 339
                self.andexpr()
                pass

            elif la_ == 2:
                self.enterOuterAlt(localctx, 2)
                self.state = 340
                self.andexpr()
                self.state = 343 
                self._errHandler.sync(self)
                _la = self._input.LA(1)
                while True:
                    self.state = 341
                    self.match(AnalogParser.XOR)
                    self.state = 342
                    self.andexpr()
                    self.state = 345 
                    self._errHandler.sync(self)
                    _la = self._input.LA(1)
                    if not (_la==15):
                        break

                pass


        except RecognitionException as re:
            localctx.exception = re
            self._errHandler.reportError(self, re)
            self._errHandler.recover(self, re)
        finally:
            self.exitRule()
        return localctx


    class OrexprContext(ParserRuleContext):
        __slots__ = 'parser'

        def __init__(self, parser, parent:ParserRuleContext=None, invokingState:int=-1):
            super().__init__(parent, invokingState)
            self.parser = parser

        def xorexpr(self, i:int=None):
            if i is None:
                return self.getTypedRuleContexts(AnalogParser.XorexprContext)
            else:
                return self.getTypedRuleContext(AnalogParser.XorexprContext,i)


        def OR(self, i:int=None):
            if i is None:
                return self.getTokens(AnalogParser.OR)
            else:
                return self.getToken(AnalogParser.OR, i)

        def getRuleIndex(self):
            return AnalogParser.RULE_orexpr

        def enterRule(self, listener:ParseTreeListener):
            if hasattr( listener, "enterOrexpr" ):
                listener.enterOrexpr(self)

        def exitRule(self, listener:ParseTreeListener):
            if hasattr( listener, "exitOrexpr" ):
                listener.exitOrexpr(self)

        def accept(self, visitor:ParseTreeVisitor):
            if hasattr( visitor, "visitOrexpr" ):
                return visitor.visitOrexpr(self)
            else:
                return visitor.visitChildren(self)




    def orexpr(self):

        localctx = AnalogParser.OrexprContext(self, self._ctx, self.state)
        self.enterRule(localctx, 70, self.RULE_orexpr)
        self._la = 0 # Token type
        try:
            self.state = 357
            self._errHandler.sync(self)
            la_ = self._interp.adaptivePredict(self._input,41,self._ctx)
            if la_ == 1:
                self.enterOuterAlt(localctx, 1)
                self.state = 349
                self.xorexpr()
                pass

            elif la_ == 2:
                self.enterOuterAlt(localctx, 2)
                self.state = 350
                self.xorexpr()
                self.state = 353 
                self._errHandler.sync(self)
                _la = self._input.LA(1)
                while True:
                    self.state = 351
                    self.match(AnalogParser.OR)
                    self.state = 352
                    self.xorexpr()
                    self.state = 355 
                    self._errHandler.sync(self)
                    _la = self._input.LA(1)
                    if not (_la==14):
                        break

                pass


        except RecognitionException as re:
            localctx.exception = re
            self._errHandler.reportError(self, re)
            self._errHandler.recover(self, re)
        finally:
            self.exitRule()
        return localctx


    class ExprContext(ParserRuleContext):
        __slots__ = 'parser'

        def __init__(self, parser, parent:ParserRuleContext=None, invokingState:int=-1):
            super().__init__(parent, invokingState)
            self.parser = parser

        def orexpr(self):
            return self.getTypedRuleContext(AnalogParser.OrexprContext,0)


        def getRuleIndex(self):
            return AnalogParser.RULE_expr

        def enterRule(self, listener:ParseTreeListener):
            if hasattr( listener, "enterExpr" ):
                listener.enterExpr(self)

        def exitRule(self, listener:ParseTreeListener):
            if hasattr( listener, "exitExpr" ):
                listener.exitExpr(self)

        def accept(self, visitor:ParseTreeVisitor):
            if hasattr( visitor, "visitExpr" ):
                return visitor.visitExpr(self)
            else:
                return visitor.visitChildren(self)




    def expr(self):

        localctx = AnalogParser.ExprContext(self, self._ctx, self.state)
        self.enterRule(localctx, 72, self.RULE_expr)
        try:
            self.enterOuterAlt(localctx, 1)
            self.state = 359
            self.orexpr()
        except RecognitionException as re:
            localctx.exception = re
            self._errHandler.reportError(self, re)
            self._errHandler.recover(self, re)
        finally:
            self.exitRule()
        return localctx



    def sempred(self, localctx:RuleContext, ruleIndex:int, predIndex:int):
        if self._predicates == None:
            self._predicates = dict()
        self._predicates[23] = self.iexpr_sempred
        self._predicates[29] = self.mexpr_sempred
        self._predicates[30] = self.aexpr_sempred
        self._predicates[31] = self.cexpr_sempred
        self._predicates[32] = self.eqexpr_sempred
        pred = self._predicates.get(ruleIndex, None)
        if pred is None:
            raise Exception("No predicate with index:" + str(ruleIndex))
        else:
            return pred(localctx, predIndex)

    def iexpr_sempred(self, localctx:IexprContext, predIndex:int):
            if predIndex == 0:
                return self.precpred(self._ctx, 1)
         

    def mexpr_sempred(self, localctx:MexprContext, predIndex:int):
            if predIndex == 1:
                return self.precpred(self._ctx, 3)
         

            if predIndex == 2:
                return self.precpred(self._ctx, 2)
         

            if predIndex == 3:
                return self.precpred(self._ctx, 1)
         

    def aexpr_sempred(self, localctx:AexprContext, predIndex:int):
            if predIndex == 4:
                return self.precpred(self._ctx, 2)
         

            if predIndex == 5:
                return self.precpred(self._ctx, 1)
         

    def cexpr_sempred(self, localctx:CexprContext, predIndex:int):
            if predIndex == 6:
                return self.precpred(self._ctx, 1)
         

    def eqexpr_sempred(self, localctx:EqexprContext, predIndex:int):
            if predIndex == 7:
                return self.precpred(self._ctx, 1)
         




