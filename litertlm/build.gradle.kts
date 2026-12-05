import java.net.URI
import java.security.MessageDigest

plugins {
    id("com.android.library")
    id("org.jetbrains.kotlin.android")
}

// Google LiteRT-LM (Apache-2.0) built from upstream main, pinned, because the Kotlin
// SessionConfig.applyPromptTemplate switch (needed to start Gemma's answer with words already
// agreed on) is not in a Maven release yet (0.20.1 lacks it). Kotlin sources are vendored as-is
// from the same commit; the JNI library comes from this repo's "litertlm-main" CI job, published
// as a pre-release and checked by SHA-256. Go back to the Maven artifact once a release has it.
// Upstream commit: 54d04ba334708ce2a6671636d716d8fd9a276622 (workflow litertlm-main, run 47471124416).
val jniRelease = "https://github.com/kushagrakshatri/hearsay/releases/download/litertlm-54d04ba"
val jniLibs = mapOf(
    "arm64-v8a" to "f7aecbbac0b94d17093a723f019ee16e5d1797b33356b0a484e19787f7e0fb25",
    "x86_64" to "2ffde572741961afb9a2040e9de7f9a580112e17750cb6cccfc68cbf902f8d81",
)

val jniDir = layout.buildDirectory.dir("litertlm-jni").get().asFile
val fetchJni by tasks.registering {
    description = "Downloads the pinned LiteRT-LM JNI libraries (SHA-256 checked)."
    outputs.dir(jniDir)
    doLast {
        for ((abi, sha) in jniLibs) {
            val f = File(jniDir, "$abi/liblitertlm_jni.so")
            fun digest() = MessageDigest.getInstance("SHA-256").digest(f.readBytes()).joinToString("") { "%02x".format(it) }
            if (f.exists() && digest() == sha) continue
            f.parentFile.mkdirs()
            URI("$jniRelease/liblitertlm_jni-$abi.so").toURL().openStream().use { input -> f.outputStream().use { input.copyTo(it) } }
            val got = digest()
            if (got != sha) { f.delete(); throw GradleException("liblitertlm_jni ($abi): SHA-256 $got, expected $sha") }
        }
    }
}

android {
    namespace = "com.google.ai.edge.litertlm"
    compileSdk = 35

    defaultConfig {
        minSdk = 29
        consumerProguardFiles("consumer-rules.pro")
    }
    sourceSets["main"].jniLibs.srcDir(jniDir)

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
}

tasks.named("preBuild") { dependsOn(fetchJni) }

kotlin {
    compilerOptions { jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17) }
}

dependencies {
    // The LiteRT runtime and its GPU accelerator are linked into this JNI build (as in Maven 0.19.0),
    // so 0.20.1's separate litert / litert-gpu packages aren't needed.
    implementation("com.google.code.gson:gson:2.14.0")
    implementation("org.jetbrains.kotlin:kotlin-reflect:2.3.21")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.8.1")
}
