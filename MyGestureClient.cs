using UnityEngine;
using M2MqttUnity;
using uPLibrary.Networking.M2Mqtt.Messages;
using System;
using System.Security.Cryptography;
using System.Text;
using TMPro;

public class MyGestureClient : M2MqttUnityClient
{
    //  new: makes script globally accessible to jing xiang
    public static MyGestureClient Instance;

    // new: holds the most recent data for JX to read
    public GestureData latestGesture;

    public string gestureTopic = "cg4002/gesture/results";

    public TMP_Text encryptedTextUI;
    public TMP_Text gestureTextUI;

    // 32 characters = 32 bytes = 256-bit key (AES-256)
    private string encryptionKey = "12345678901234567890123456789012";

    // like python dictionary
    [System.Serializable]
    public class GestureData
    {
        public string type;
        public int frame_id;
        public int gesture_id;
        public float confidence;
    }

    // starts a singleton for comms when the game starts
    protected override void Awake()
    {
        base.Awake();
        if (Instance == null)
        {
            Instance = this;
        }
        else
        {
            Destroy(gameObject); //  prevents duplicates if scene reloads
        }
    }

    protected override void OnConnected() //called automatically by M2Mqttunityclient when mqtt connected
    {
        base.OnConnected(); //lets client finish internal setup

        // subscribe
        client.Subscribe(new string[] { gestureTopic }, new byte[] { MqttMsgBase.QOS_LEVEL_AT_MOST_ONCE });

        Debug.Log("[Unity] connected and subscribed.");
    }

    //called automatically everytime message arrives
    protected override void DecodeMessage(string topic, byte[] message)
    {
        try
        {
            //convert to string
            string encodedMsg = System.Text.Encoding.UTF8.GetString(message);
            Debug.Log("[Unity] RX (encrypted): " + encodedMsg);
            
            if (encryptedTextUI != null)
                encryptedTextUI.text = "Encrypted:\n" + encodedMsg;

            //decrypt
            string json = Decrypt(encodedMsg);

            //convert json to python dictionary equivalent
            GestureData data = JsonUtility.FromJson<GestureData>(json);
            if (data == null || data.type != "gesture_result") return;

            // new: save parsed data so jing xiang can grab it-
            latestGesture = data;

            Debug.Log($"[Unity] gesture={data.gesture_id}, confidence={data.confidence:0.00}");
            
            if (gestureTextUI != null)
            {
                gestureTextUI.text = "Gesture Result\n" + 
                                     "Frame: " + data.frame_id + "\n" + 
                                     "Gesture: " + data.gesture_id + "\n" + 
                                     "Confidence: " + data.confidence.ToString("0.00");
            }
        }
        catch (Exception e)
        {
            Debug.LogError("Decryption Error: " + e.Message);
        }
    }

    // decypts string that contains: [16 bytes iv][aes-cbc encrypted cypher text]
    private string Decrypt(string base64Input)
    {
        //convert base64 to raw bytes
        byte[] fullBytes = Convert.FromBase64String(base64Input);

        //convert shared secret key to raw bytes
        byte[] keyBytes = Encoding.UTF8.GetBytes(encryptionKey);

        //extract first 16 bytes as IV, remaining bytes as ciphertext
        byte[] iv = new byte[16];
        byte[] cipherText = new byte[fullBytes.Length - 16];
        Array.Copy(fullBytes, 0, iv, 0, 16);
        Array.Copy(fullBytes, 16, cipherText, 0, cipherText.Length);

        using (Aes aes = Aes.Create())
        {
            //configure aes key, mode, and padding
            aes.Key = keyBytes;
            aes.Mode = CipherMode.CBC;
            aes.Padding = PaddingMode.PKCS7;

            //assign the extracted iv to aes
            aes.IV = iv;

            using (ICryptoTransform decryptor = aes.CreateDecryptor(aes.Key, aes.IV))
            {
                byte[] plainBytes = decryptor.TransformFinalBlock(cipherText, 0, cipherText.Length);
                return Encoding.UTF8.GetString(plainBytes);
            }
        }
    }
}