const PROGRAM_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/programs");

fn run_program(source: &str) -> Result<String, String> {
    luffy::lang::interp::run(source).map_err(|err| err.render(source))
}

macro_rules! program_tests {
    ($($name:ident => $file:literal),* $(,)?) => {
        const PROGRAM_FILES: &[&str] = &[$($file),*];

        $(
            #[test]
            fn $name() {
                let source = include_str!(concat!("programs/", $file, ".luffy"));
                let expected = include_str!(concat!("programs/", $file, ".out")).replace("\r\n", "\n");
                let actual =
                    run_program(source).unwrap_or_else(|message| panic!("{}: {}", $file, message));
                assert_eq!(actual, expected, "{}: unexpected output", $file);
            }
        )*
    };
}

program_tests! {
    program_01_hello => "01_hello",
    program_02_arithmetic => "02_arithmetic",
    program_03_division_and_remainder => "03_division_and_remainder",
    program_04_powers => "04_powers",
    program_05_variables_and_swapping => "05_variables_and_swapping",
    program_06_strings => "06_strings",
    program_07_fstrings => "07_fstrings",
    program_08_booleans_and_logic => "08_booleans_and_logic",
    program_09_comparisons => "09_comparisons",
    program_10_membership => "10_membership",
    program_11_if_else => "11_if_else",
    program_12_ternary => "12_ternary",
    program_13_while_loop => "13_while_loop",
    program_14_for_range => "14_for_range",
    program_15_fizzbuzz => "15_fizzbuzz",
    program_16_break_and_continue => "16_break_and_continue",
    program_17_nested_loops => "17_nested_loops",
    program_18_lists_basics => "18_lists_basics",
    program_19_list_slicing => "19_list_slicing",
    program_20_list_methods => "20_list_methods",
    program_21_list_operations => "21_list_operations",
    program_22_list_iteration => "22_list_iteration",
    program_23_list_comprehensions => "23_list_comprehensions",
    program_24_nested_lists => "24_nested_lists",
    program_25_string_methods => "25_string_methods",
    program_26_string_slices => "26_string_slices",
    program_27_char_iteration => "27_char_iteration",
    program_28_functions_basics => "28_functions_basics",
    program_29_default_arguments => "29_default_arguments",
    program_30_recursion_factorial => "30_recursion_factorial",
    program_31_recursion_gcd => "31_recursion_gcd",
    program_32_closures => "32_closures",
    program_33_scope => "33_scope",
    program_34_higher_order => "34_higher_order",
    program_35_builtins => "35_builtins",
    program_36_type_conversions => "36_type_conversions",
    program_37_bubble_sort => "37_bubble_sort",
    program_38_binary_search => "38_binary_search",
    program_39_prime_sieve => "39_prime_sieve",
    program_40_count_words => "40_count_words",
    program_41_caesar_cipher => "41_caesar_cipher",
    program_42_palindrome => "42_palindrome",
    program_43_anagrams => "43_anagrams",
    program_44_collatz => "44_collatz",
    program_45_fibonacci_list => "45_fibonacci_list",
    program_46_matrix_multiply => "46_matrix_multiply",
    program_47_stack_machine => "47_stack_machine",
    program_48_temperature_table => "48_temperature_table",
    program_49_number_stats => "49_number_stats",
    program_50_grade_report => "50_grade_report",
}

#[test]
fn every_program_file_is_listed_and_has_expected_output() {
    let mut names: Vec<String> = std::fs::read_dir(PROGRAM_DIR)
        .expect("tests/programs should exist")
        .map(|entry| {
            entry
                .expect("readable directory entry")
                .file_name()
                .into_string()
                .expect("utf-8 file name")
        })
        .filter_map(|name| name.strip_suffix(".luffy").map(str::to_string))
        .collect();
    names.sort();

    let mut listed: Vec<String> = PROGRAM_FILES.iter().map(|name| name.to_string()).collect();
    listed.sort();

    assert_eq!(
        names, listed,
        "every .luffy file in tests/programs must be listed in program_tests!"
    );
    assert_eq!(names.len(), 50, "phase 2 expects 50 example programs");
    for name in &names {
        let expected = format!("{PROGRAM_DIR}/{name}.out");
        assert!(
            std::path::Path::new(&expected).is_file(),
            "missing expected output {expected}"
        );
    }
}
