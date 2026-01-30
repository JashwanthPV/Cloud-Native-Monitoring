import smtplib

smtp_server = "smtp.gmail.com"
port = 587
sender_email = "eng23cse@dsu.edu.in"
password = "gjafditxytkmfoef"
receiver_email = "eng23cse@dsu.edu.in"

try:
    server = smtplib.SMTP(smtp_server, port)
    server.starttls()
    server.login(sender_email, password)
    server.sendmail(sender_email, receiver_email, "Subject: SMTP Test\n\nSMTP test from Python.")
    print("✅ Email sent!")
except Exception as e:
    print("❌ Error:", e)
finally:
    server.quit()
