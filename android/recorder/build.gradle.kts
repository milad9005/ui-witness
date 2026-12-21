plugins { id("com.android.library") }

android {
    namespace = "lab.ledger"
    compileSdk = 37
    defaultConfig { minSdk = 26 }
    // JVM tests of what needs no device (the serializer, non-finite numbers): android.jar's stubs return defaults
    // (Log), and org.json comes from json.org, which refuses NaN and the infinities as Android's does.
    testOptions { unitTests.isReturnDefaultValues = true }
}
dependencies {
    compileOnly("androidx.compose.ui:ui:1.12.1")
    compileOnly("androidx.recyclerview:recyclerview:1.2.1")
    testImplementation("junit:junit:4.13.2")
    testImplementation("org.json:json:20231013")
}
