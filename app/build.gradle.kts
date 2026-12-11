import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
}

android {
    namespace = "com.oryon.ai"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.oryon.ai"
        minSdk = 29
        targetSdk = 35
        versionCode = 2
        versionName = "1.0.0-ultra"

        ndk {
            abiFilters += listOf("arm64-v8a")
        }
    }

    flavorDimensions += "silicon"
    productFlavors {
        create("universal") {
            dimension = "silicon"
            buildConfigField("String", "ORYON_SILICON_PROFILE", "\"UNIVERSAL_ARM64\"")
        }
        create("sm8750") {
            dimension = "silicon"
            applicationIdSuffix = ".sm8750"
            versionNameSuffix = "-sm8750"
            buildConfigField("String", "ORYON_SILICON_PROFILE", "\"SM8750_HTP_V79\"")
            ndk {
                abiFilters += "arm64-v8a"
            }
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    buildFeatures {
        compose = true
        buildConfig = true
    }

    packaging {
        resources {
            excludes += "/META-INF/{AL2.0,LGPL2.1}"
            excludes += "META-INF/versions/9/OSGI-INF/MANIFEST.MF"
        }
        jniLibs {
            useLegacyPackaging = true
            excludes += listOf(
                "**/libQnnHtpV68*",
                "**/libQnnHtpV69*",
                "**/libQnnHtpV73*",
                "**/libQnnHtpV75*",
                "**/libQnnHtpV81*",
                "**/libQnnHtpPrepare.so",
            )
        }
    }
}

kotlin {
    compilerOptions {
        jvmTarget.set(JvmTarget.JVM_17)
    }
}

dependencies {
    implementation(platform("androidx.compose:compose-bom:2024.10.01"))
    implementation("androidx.core:core-ktx:1.15.0")
    implementation("androidx.activity:activity-compose:1.9.3")
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.ui:ui-graphics")
    implementation("androidx.compose.material3:material3")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.11.0")
    implementation("com.google.ai.edge.litertlm:litertlm-android:0.18.1")
    implementation("com.google.ai.edge.litert:litert-npu-runtime-qualcomm:2.3.0")
    implementation("com.qualcomm.qti:qnn-runtime:2.51.0")
    implementation("org.bouncycastle:bcprov-jdk18on:1.87")
    testImplementation("junit:junit:4.13.2")
    testImplementation("org.json:json:20240303")
}
